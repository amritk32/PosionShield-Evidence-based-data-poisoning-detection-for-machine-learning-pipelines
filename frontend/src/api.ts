import type {
  AnalyticsOutput,
  ApiErrorPayload,
  DatasetInfo,
  DatasetUploadResponse,
  PreprocessingOutput,
  TaskType,
} from "./types";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";
const ANALYTICS_POLL_INTERVAL_MS = 1500;
const ANALYTICS_POLL_ATTEMPTS = 80;
const CONFIGURE_RETRY_ATTEMPTS = 5;

export class ApiError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function request<T>(
  path: string,
  init?: RequestInit,
): Promise<{ data: T; status: number }> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, init);
  } catch (error) {
    const message =
      error instanceof Error ? error.message : "Network request failed.";
    throw new ApiError(
      `Could not reach the PoisonShield API. Make sure the FastAPI server is running. ${message}`,
      0,
    );
  }

  const text = await response.text();
  let body: unknown;
  try {
    body = text ? JSON.parse(text) : null;
  } catch {
    body = text;
  }
  if (!response.ok) {
    const payload = body as ApiErrorPayload;
    const detail = payload?.detail;
    const message = Array.isArray(detail)
      ? detail.map((item) => item.msg ?? "Invalid request").join("; ")
      : typeof detail === "string"
        ? detail
        : payload?.errors?.join("; ") || `Request failed (${response.status}).`;
    throw new ApiError(message, response.status);
  }
  return { data: body as T, status: response.status };
}

export async function uploadDataset(
  file: File,
  datasetName: string,
): Promise<DatasetUploadResponse> {
  const body = new FormData();
  body.append("file", file);
  body.append("dataset_name", datasetName);
  const { data } = await request<DatasetUploadResponse>("/datasets", {
    method: "POST",
    body,
  });
  return data;
}

export async function getAnalytics(
  datasetId: string,
): Promise<AnalyticsOutput | { status: "running" }> {
  const { data } = await request<AnalyticsOutput | { status: "running" }>(
    `/analytics/${datasetId}`,
  );
  return data;
}

export async function getDataset(datasetId: string): Promise<DatasetInfo> {
  const { data } = await request<DatasetInfo>(`/datasets/${datasetId}`);
  return data;
}

export async function runAnalytics(
  datasetId: string,
  targetColumn: string,
  taskType: TaskType,
  onProgress: (attempt: number, total: number) => void,
): Promise<AnalyticsOutput> {
  try {
    await request<{ dataset_id: string }>("/analytics/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        dataset_id: datasetId,
        target_column: targetColumn,
        task_type: taskType,
        random_seed: 42,
      }),
    });
  } catch (error) {
    if (!(error instanceof ApiError) || error.status !== 409) {
      throw error;
    }
  }

  for (let attempt = 1; attempt <= ANALYTICS_POLL_ATTEMPTS; attempt += 1) {
    onProgress(attempt, ANALYTICS_POLL_ATTEMPTS);
    try {
      const result = await getAnalytics(datasetId);
      if ("dataset_profile" in result) {
        return result;
      }
    } catch (error) {
      if (!(error instanceof ApiError) || error.status !== 404) {
        throw error;
      }
    }
    await new Promise((resolve) =>
      window.setTimeout(resolve, ANALYTICS_POLL_INTERVAL_MS),
    );
  }
  throw new ApiError(
    "Analysis is taking longer than expected. Check the backend and try opening this dataset again.",
    408,
  );
}

export async function configurePreprocessing(
  datasetId: string,
): Promise<PreprocessingOutput> {
  for (let attempt = 0; attempt < CONFIGURE_RETRY_ATTEMPTS; attempt += 1) {
    try {
      const { data } = await request<PreprocessingOutput>(
        "/preprocessing/configure",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ dataset_id: datasetId }),
        },
      );
      return data;
    } catch (error) {
      if (
        !(error instanceof ApiError) ||
        error.status !== 409 ||
        !error.message.toLowerCase().includes("still running") ||
        attempt === CONFIGURE_RETRY_ATTEMPTS - 1
      ) {
        throw error;
      }
      await new Promise((resolve) => window.setTimeout(resolve, 750));
    }
  }
  throw new ApiError("Could not create preprocessing recommendations.", 500);
}

export async function executePreprocessing(
  configuration: PreprocessingOutput,
): Promise<PreprocessingOutput> {
  if (!configuration.configuration_id) {
    throw new ApiError(
      "The preprocessing configuration has no ID. Generate recommendations again.",
      422,
    );
  }
  const { data } = await request<PreprocessingOutput>(
    "/preprocessing/execute",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        dataset_id: configuration.dataset_id,
        configuration_id: configuration.configuration_id,
        column_decisions: configuration.column_decisions,
        test_size: 0.2,
        random_seed: 42,
        stratify: configuration.task_type !== "regression",
      }),
    },
  );
  return data;
}

