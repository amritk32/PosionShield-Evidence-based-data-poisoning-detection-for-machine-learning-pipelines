import React, { useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowDownRight,
  ArrowRight,
  Copy,
  BarChart3,
  Check,
  CheckCircle2,
  ChevronDown,
  CircleHelp,
  CirclePlay,
  CloudUpload,
  Database,
  FileSpreadsheet,
  Fingerprint,
  FlaskConical,
  Gauge,
  HardDrive,
  Layers3,
  LoaderCircle,
  LockKeyhole,
  PanelLeftClose,
  RotateCcw,
  Shield,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Table2,
  X,
  XCircle,
} from "lucide-react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  ApiError,
  configurePreprocessing,
  executePreprocessing,
  getAnalytics,
  getDataset,
  runAnalytics,
  uploadDataset,
} from "./api";
import type {
  AnalyticsOutput,
  ColumnAnalytics,
  ColumnDecision,
  DatasetInfo,
  DecisionStatus,
  PreprocessingOutput,
  TaskType,
} from "./types";

type WorkspaceView = "analyzer" | "preprocessor";
type WorkflowPhase =
  | "empty"
  | "uploaded"
  | "analyzing"
  | "configuring"
  | "review"
  | "executing"
  | "complete";

const TASK_OPTIONS: { value: TaskType; label: string; detail: string }[] = [
  {
    value: "binary_classification",
    label: "Binary classification",
    detail: "Two outcome classes",
  },
  {
    value: "multiclass_classification",
    label: "Multiclass classification",
    detail: "Three or more classes",
  },
  { value: "regression", label: "Regression", detail: "Continuous outcome" },
];

const STRATEGY_FIELDS = [
  "missing_strategy",
  "encoding_strategy",
  "numerical_transform",
  "scaling_strategy",
  "drop_column",
] as const;

const chartColors = ["#19d6a0", "#6e9dff", "#d0a6ff", "#eebd6c", "#ff7f8c"];

function formatNumber(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return new Intl.NumberFormat("en", {
    maximumFractionDigits: digits,
  }).format(value);
}

function formatPercent(value: number | null | undefined): string {
  return value === null || value === undefined ? "—" : `${formatNumber(value)}%`;
}

function humanize(value: string): string {
  return value.replaceAll("_", " ");
}

function displayError(error: unknown): string {
  if (error instanceof ApiError) return error.message;
  return error instanceof Error ? error.message : "An unexpected error occurred.";
}

function App() {
  const [dataset, setDataset] = useState<DatasetInfo | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [datasetName, setDatasetName] = useState("");
  const [targetColumn, setTargetColumn] = useState("");
  const [taskType, setTaskType] = useState<TaskType>("binary_classification");
  const [analytics, setAnalytics] = useState<AnalyticsOutput | null>(null);
  const [configuration, setConfiguration] = useState<PreprocessingOutput | null>(
    null,
  );
  const [originalDecisions, setOriginalDecisions] = useState<ColumnDecision[]>(
    [],
  );
  const [execution, setExecution] = useState<PreprocessingOutput | null>(null);
  const [phase, setPhase] = useState<WorkflowPhase>("empty");
  const [view, setView] = useState<WorkspaceView>("analyzer");
  const [progress, setProgress] = useState({ current: 0, total: 80 });
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [uploading, setUploading] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [search, setSearch] = useState("");
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const inputRef = React.useRef<HTMLInputElement>(null);
  const restoreStartedRef = React.useRef(false);

  const busy =
    uploading ||
    phase === "analyzing" ||
    phase === "configuring" ||
    phase === "executing";

  React.useEffect(() => {
    const datasetId = window.sessionStorage.getItem("poisonShield.datasetId");
    if (!datasetId || restoreStartedRef.current) return;
    restoreStartedRef.current = true;
    let cancelled = false;
    setUploading(true);

    const restore = async () => {
      try {
        const savedDataset = await getDataset(datasetId);
        if (cancelled) return;
        setDataset(savedDataset);
        setDatasetName(savedDataset.dataset_name);
        setTargetColumn(savedDataset.column_names.at(-1) ?? "");
        setPhase("uploaded");
        setNotice("Restored your last dataset. Choose the target and task to continue.");

        let savedAnalytics: AnalyticsOutput | null = null;
        for (let attempt = 0; attempt < 80; attempt += 1) {
          try {
            const result = await getAnalytics(datasetId);
            if ("dataset_profile" in result) {
              savedAnalytics = result;
              break;
            }
          } catch (restoreError) {
            if (!(restoreError instanceof ApiError) || restoreError.status !== 404) {
              throw restoreError;
            }
            break;
          }
          await new Promise((resolve) => window.setTimeout(resolve, 1500));
          if (cancelled) return;
        }

        if (!savedAnalytics || cancelled) return;
        setAnalytics(savedAnalytics);
        setTargetColumn(savedAnalytics.dataset_profile.target_column);
        setTaskType(savedAnalytics.dataset_profile.task_type);
        setPhase("configuring");
        setNotice("Restoring the saved analysis and preparing its review queue…");
        const savedConfiguration = await configurePreprocessing(datasetId);
        if (cancelled) return;
        setConfiguration(savedConfiguration);
        setOriginalDecisions(savedConfiguration.column_decisions);
        setPhase("review");
        setNotice("Dataset and analysis restored. Continue with the preprocessing review.");
      } catch (restoreError) {
        if (cancelled) return;
        setPhase("uploaded");
        setError(`Could not restore the saved dataset. ${displayError(restoreError)}`);
      } finally {
        if (!cancelled) setUploading(false);
      }
    };

    void restore();
    return () => {
      cancelled = true;
      restoreStartedRef.current = false;
    };
  }, []);

  const selectFile = (candidate?: File) => {
    if (!candidate) return;
    setError("");
    if (!candidate.name.toLowerCase().endsWith(".csv")) {
      setError("Upload a comma-separated values (.csv) file.");
      return;
    }
    setFile(candidate);
    setDatasetName((current) =>
      current.trim() ? current : candidate.name.replace(/\.csv$/i, ""),
    );
  };

  const handleUpload = async () => {
    if (!file || !datasetName.trim()) return;
    setError("");
    setNotice("");
    setUploading(true);
    try {
      const result = await uploadDataset(file, datasetName.trim());
      if (!result.is_valid || !result.dataset) {
        setError(result.errors.join(" ") || "This file could not be validated.");
        return;
      }
      setDataset(result.dataset);
      window.sessionStorage.setItem(
        "poisonShield.datasetId",
        result.dataset.dataset_id,
      );
      setTargetColumn(result.dataset.column_names.at(-1) ?? "");
      setAnalytics(null);
      setConfiguration(null);
      setOriginalDecisions([]);
      setExecution(null);
      setPhase("uploaded");
      setView("analyzer");
      setNotice(
        result.warnings.length > 0
          ? result.warnings.join(" ")
          : "Dataset validated and stored. The original source file remains unchanged.",
      );
    } catch (uploadError) {
      setError(displayError(uploadError));
    } finally {
      setUploading(false);
    }
  };

  const handleAnalyze = async () => {
    if (!dataset || !targetColumn) return;
    setError("");
    setNotice("");
    setAnalytics(null);
    setConfiguration(null);
    setExecution(null);
    setPhase("analyzing");
    let result: AnalyticsOutput;
    try {
      result = await runAnalytics(
        dataset.dataset_id,
        targetColumn,
        taskType,
        (current, total) => setProgress({ current, total }),
      );
      setAnalytics(result);
    } catch (analysisError) {
      setPhase("uploaded");
      setError(displayError(analysisError));
      return;
    }
    setPhase("configuring");
    setNotice(
      "Analysis complete. Preparing evidence-based preprocessing recommendations…",
    );
    try {
      const recommendations = await configurePreprocessing(dataset.dataset_id);
      setConfiguration(recommendations);
      setOriginalDecisions(recommendations.column_decisions);
      setPhase("review");
      setView("analyzer");
      setNotice(
        "Analysis and preprocessing recommendations are ready. Review recommendations before applying anything.",
      );
    } catch (configurationError) {
      setPhase("review");
      setView("analyzer");
      setError(
        `Analysis is complete, but preprocessing recommendations could not be loaded. ${displayError(configurationError)}`,
      );
    }
  };

  const updateDecision = (
    columnName: string,
    field: keyof ColumnDecision,
    value: string | boolean | null,
  ) => {
    if (!configuration) return;
    setConfiguration((current) => {
      if (!current) return current;
      const baseline = originalDecisions.find(
        (item) => item.column_name === columnName,
      );
      const decisions = current.column_decisions.map((decision) => {
        if (decision.column_name !== columnName) return decision;
        const updated = { ...decision, [field]: value };
        const hasOverride =
          baseline !== undefined &&
          STRATEGY_FIELDS.some(
            (strategyField) =>
              updated[strategyField] !== baseline[strategyField],
          );
        return {
          ...updated,
          manual_override: hasOverride,
          manual_override_reason: hasOverride
            ? updated.manual_override_reason
            : null,
        };
      });
      return { ...current, column_decisions: decisions };
    });
  };

  const updateDecisionStatus = (
    columnName: string,
    status: DecisionStatus,
  ) => {
    if (!configuration) return;
    setConfiguration((current) =>
      current
        ? {
            ...current,
            column_decisions: current.column_decisions.map((decision) =>
              decision.column_name === columnName
                ? { ...decision, status }
                : decision,
            ),
          }
        : current,
    );
  };

  const approveNonDestructive = () => {
    if (!configuration) return;
    setConfiguration((current) =>
      current
        ? {
            ...current,
            column_decisions: current.column_decisions.map((decision) =>
              decision.drop_column || decision.status !== "pending"
                ? decision
                : { ...decision, status: "approved" },
            ),
          }
        : current,
    );
  };

  const handleExecute = async () => {
    if (!configuration) return;
    setError("");
    setNotice("");
    setPhase("executing");
    try {
      const result = await executePreprocessing(configuration);
      setExecution(result);
      setConfiguration(result);
      setPhase("complete");
      setNotice("Approved preprocessing has been applied to versioned train/test outputs.");
    } catch (executionError) {
      setPhase("review");
      setError(displayError(executionError));
    }
  };

  const resetWorkspace = () => {
    if (busy) return;
    setDataset(null);
    window.sessionStorage.removeItem("poisonShield.datasetId");
    setFile(null);
    setDatasetName("");
    setTargetColumn("");
    setAnalytics(null);
    setConfiguration(null);
    setOriginalDecisions([]);
    setExecution(null);
    setPhase("empty");
    setView("analyzer");
    setError("");
    setNotice("");
  };

  const pendingCount =
    configuration?.column_decisions.filter((item) => item.status === "pending")
      .length ?? 0;
  const unresolvedOverrides =
    configuration?.column_decisions.filter(
      (item) => item.manual_override && !item.manual_override_reason?.trim(),
    ).length ?? 0;
  const canExecute =
    Boolean(configuration?.configuration_id) &&
    pendingCount === 0 &&
    unresolvedOverrides === 0 &&
    phase !== "executing";

  return (
    <div className="app-shell">
      <div className="ambient ambient-one" />
      <div className="ambient ambient-two" />
      <aside className={`sidebar ${mobileNavOpen ? "sidebar-open" : ""}`}>
        <div className="brand-row">
          <div className="brand-mark">
            <Shield className="brand-shield" size={19} strokeWidth={2.5} />
            <Activity className="brand-pulse" size={11} strokeWidth={3} />
          </div>
          <div className="brand-name">
            POISON<span>SHIELD</span>
            <small>DATA INTELLIGENCE</small>
          </div>
          <button
            className="icon-button sidebar-close"
            aria-label="Close navigation"
            onClick={() => setMobileNavOpen(false)}
          >
            <PanelLeftClose size={17} />
          </button>
        </div>

        <div className="workspace-label">WORKSPACE</div>
        <nav className="side-nav" aria-label="Main navigation">
          <button
            className={`nav-item ${view === "analyzer" ? "active" : ""}`}
            onClick={() => {
              setView("analyzer");
              setMobileNavOpen(false);
            }}
          >
            <BarChart3 size={17} />
            <span>Analyzer</span>
            {analytics && <span className="nav-dot complete-dot" />}
          </button>
          <button
            className={`nav-item ${view === "preprocessor" ? "active" : ""}`}
            onClick={() => {
              if (!configuration) {
                setError("Run analysis first to generate preprocessing recommendations.");
                return;
              }
              setView("preprocessor");
              setMobileNavOpen(false);
            }}
            disabled={!configuration}
          >
            <Layers3 size={17} />
            <span>Preprocessor</span>
            {configuration && (
              <span
                className={`nav-dot ${phase === "complete" ? "complete-dot" : ""}`}
              />
            )}
          </button>
        </nav>

        <div className="workspace-label pipeline-label">PIPELINE</div>
        <div className="pipeline-rail">
          <PipelineItem
            number="01"
            label="Data ingestion"
            state={dataset ? "complete" : phase === "empty" ? "active" : "complete"}
            onClick={() => inputRef.current?.click()}
          />
          <PipelineItem
            number="02"
            label="Intelligence analysis"
            state={
              analytics
                ? "complete"
                : phase === "analyzing"
                  ? "active"
                  : "upcoming"
            }
            onClick={() => setView("analyzer")}
          />
          <PipelineItem
            number="03"
            label="Human-led preparation"
            state={
              phase === "complete"
                ? "complete"
                : phase === "review" || phase === "executing"
                  ? "active"
                  : "upcoming"
            }
            onClick={() => configuration && setView("preprocessor")}
          />
        </div>

        <div className="sidebar-spacer" />
        <div className="sidebar-security">
          <div className="security-icon">
            <LockKeyhole size={15} />
          </div>
          <div>
            <strong>Source protected</strong>
            <span>Original data is immutable</span>
          </div>
          <ShieldCheck size={15} className="security-check" />
        </div>
        <div className="sidebar-footer">
          <div className="avatar">PS</div>
          <div className="user-meta">
            <strong>Analyst workspace</strong>
            <span>Local session</span>
          </div>
          <span className="online-indicator" />
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <button
            className="icon-button mobile-menu"
            aria-label="Open navigation"
            onClick={() => setMobileNavOpen(true)}
          >
            <PanelLeftClose size={19} />
          </button>
          <div className="breadcrumbs">
            <span>PoisonShield</span>
            <span className="breadcrumb-separator">/</span>
            <strong>
              {view === "analyzer" ? "Intelligence analyzer" : "Preprocessing"}
            </strong>
          </div>
          <div className="topbar-right">
            {dataset && (
              <div className="dataset-pill">
                <span className="pulse-dot" />
                <span className="dataset-pill-name">{dataset.dataset_name}</span>
              </div>
            )}
            <span className="environment-pill">
              <span className="environment-dot" />
              REST API
            </span>
            <button
              className="icon-button"
              aria-label="Start a new dataset"
              title="Start a new dataset"
              disabled={busy}
              onClick={resetWorkspace}
            >
              <RotateCcw size={16} />
            </button>
          </div>
        </header>

        <div className="content-wrap">
          <section className="page-intro">
            <div className="eyebrow">
              <span className="eyebrow-mark" />
              EVIDENCE-GROUNDED DATA WORKSPACE
            </div>
            <div className="intro-row">
              <div>
                <h1>
                  Protect the signal.
                  <br />
                  <em>Prepare with confidence.</em>
                </h1>
                <p className="intro-copy">
                  Explore data quality and anomaly evidence, then shape a
                  preprocessing pipeline with a human in control at every step.
                </p>
              </div>
              <div className="intro-orbit" aria-hidden="true">
                <div className="orbit orbit-outer" />
                <div className="orbit orbit-inner" />
                <div className="orbit-core">
                  <ShieldCheck size={29} strokeWidth={1.4} />
                </div>
                <span className="orbit-particle particle-a" />
                <span className="orbit-particle particle-b" />
              </div>
            </div>
          </section>

          <WorkflowStepper phase={phase} />

          <AnimatePresence mode="wait">
            {error && (
              <motion.div
                key="error"
                className="alert alert-error"
                initial={{ opacity: 0, y: -8 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -8 }}
                role="alert"
              >
                <AlertTriangle size={17} />
                <span>{error}</span>
                <button
                  className="alert-dismiss"
                  aria-label="Dismiss error"
                  onClick={() => setError("")}
                >
                  <X size={15} />
                </button>
              </motion.div>
            )}
          </AnimatePresence>
          {notice && !error && (
            <div className="alert alert-notice">
              <CheckCircle2 size={17} />
              <span>{notice}</span>
              <button
                className="alert-dismiss"
                aria-label="Dismiss message"
                onClick={() => setNotice("")}
              >
                <X size={15} />
              </button>
            </div>
          )}

          {!dataset ? (
            <UploadWorkspace
              file={file}
              datasetName={datasetName}
              uploading={uploading}
              dragging={dragging}
              inputRef={inputRef}
              onFile={selectFile}
              onDatasetName={setDatasetName}
              onUpload={handleUpload}
              onDragging={setDragging}
            />
          ) : phase === "uploaded" ? (
            <TargetSetup
              dataset={dataset}
              targetColumn={targetColumn}
              taskType={taskType}
              busy={busy}
              onTarget={setTargetColumn}
              onTask={setTaskType}
              onAnalyze={handleAnalyze}
            />
          ) : phase === "analyzing" || phase === "configuring" ? (
            <AnalysisLoading
              phase={phase}
              progress={progress}
              rowCount={dataset.row_count}
              columnCount={dataset.column_count}
            />
          ) : view === "analyzer" && analytics ? (
            <AnalyzerView
              dataset={dataset}
              analytics={analytics}
              configuration={configuration}
              onGoPreprocessor={() => setView("preprocessor")}
              onCopyDatasetId={async () => {
                try {
                  await navigator.clipboard.writeText(dataset.dataset_id);
                  setNotice("Dataset ID copied to clipboard.");
                } catch (clipboardError) {
                  setError(
                    `Could not copy the dataset ID. ${displayError(clipboardError)}`,
                  );
                }
              }}
              onChangeTarget={() => {
                setPhase("uploaded");
                setAnalytics(null);
                setConfiguration(null);
                setOriginalDecisions([]);
                setExecution(null);
              }}
            />
          ) : view === "preprocessor" && configuration ? (
            <PreprocessorView
              dataset={dataset}
              configuration={configuration}
              execution={execution}
              phase={phase}
              search={search}
              onSearch={setSearch}
              onDecision={updateDecision}
              onStatus={updateDecisionStatus}
              onApproveNonDestructive={approveNonDestructive}
              onExecute={handleExecute}
              canExecute={canExecute}
              pendingCount={pendingCount}
              unresolvedOverrides={unresolvedOverrides}
              onBackToAnalyzer={() => setView("analyzer")}
            />
          ) : (
            <div className="empty-panel">
              <LoaderCircle className="spin" size={24} />
              <span>Preparing your workspace…</span>
            </div>
          )}
          <footer className="app-footer">
            <span>POISONSHIELD · EVIDENCE-GROUNDED ANALYTICS</span>
            <span>
              <ShieldCheck size={13} />
              Your original dataset is never overwritten
            </span>
          </footer>
        </div>
      </main>
    </div>
  );
}

function PipelineItem({
  number,
  label,
  state,
  onClick,
}: {
  number: string;
  label: string;
  state: "complete" | "active" | "upcoming";
  onClick?: () => void;
}) {
  return (
    <button
      className={`pipeline-item pipeline-${state}`}
      onClick={onClick}
      type="button"
    >
      <span className="pipeline-node">
        {state === "complete" ? <Check size={12} /> : number}
      </span>
      <span className="pipeline-label-text">{label}</span>
      {state === "active" && <span className="pipeline-active-dot" />}
    </button>
  );
}

function WorkflowStepper({ phase }: { phase: WorkflowPhase }) {
  const steps = [
    { id: "ingest", label: "Ingest", index: 1 },
    { id: "analyze", label: "Analyze", index: 2 },
    { id: "prepare", label: "Human review", index: 3 },
    { id: "execute", label: "Prepare data", index: 4 },
  ];
  const completed =
    phase === "empty"
      ? 0
      : phase === "uploaded"
        ? 1
        : phase === "analyzing" || phase === "configuring"
          ? 1
          : phase === "review"
            ? 2
            : phase === "executing"
              ? 3
              : 4;

  return (
    <div className="workflow-card">
      <div className="workflow-top">
        <span className="section-overline">ACTIVE WORKFLOW</span>
        <span className="workflow-status">
          <span className={phase === "empty" ? "muted-status-dot" : "pulse-dot"} />
          {phase === "empty"
            ? "Waiting for dataset"
            : phase === "complete"
              ? "Preparation complete"
              : phase === "analyzing" || phase === "configuring"
                ? "In progress"
                : "Human approval required"}
        </span>
      </div>
      <div className="stepper">
        {steps.map((step, index) => {
          const done = completed >= step.index;
          const active =
            !done && completed + 1 === step.index && phase !== "empty";
          return (
            <React.Fragment key={step.id}>
              <div className={`step ${done ? "step-done" : ""} ${active ? "step-active" : ""}`}>
                <span className="step-node">
                  {done ? <Check size={13} strokeWidth={2.6} /> : `0${step.index}`}
                </span>
                <span>{step.label}</span>
              </div>
              {index < steps.length - 1 && (
                <div className={`step-connector ${done ? "connector-done" : ""}`} />
              )}
            </React.Fragment>
          );
        })}
      </div>
    </div>
  );
}

function UploadWorkspace({
  file,
  datasetName,
  uploading,
  dragging,
  inputRef,
  onFile,
  onDatasetName,
  onUpload,
  onDragging,
}: {
  file: File | null;
  datasetName: string;
  uploading: boolean;
  dragging: boolean;
  inputRef: React.RefObject<HTMLInputElement | null>;
  onFile: (file?: File) => void;
  onDatasetName: (name: string) => void;
  onUpload: () => void;
  onDragging: (dragging: boolean) => void;
}) {
  return (
    <motion.section
      className="upload-layout"
      initial={{ opacity: 0, y: 14 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.42 }}
    >
      <div className="upload-main-card panel">
        <div className="panel-heading">
          <div>
            <div className="section-overline">START WITH YOUR DATA</div>
            <h2>Bring a dataset into focus.</h2>
            <p>
              Upload a CSV to begin a transparent, evidence-led review of your
              machine-learning data.
            </p>
          </div>
          <div className="heading-icon">
            <Database size={21} />
          </div>
        </div>
        <input
          ref={inputRef}
          className="visually-hidden"
          type="file"
          accept=".csv,text/csv"
          onChange={(event) => {
            onFile(event.currentTarget.files?.[0]);
            event.currentTarget.value = "";
          }}
        />
        <button
          type="button"
          className={`drop-zone ${dragging ? "drop-zone-active" : ""} ${file ? "drop-zone-filled" : ""}`}
          onClick={() => inputRef.current?.click()}
          onDragOver={(event) => {
            event.preventDefault();
            onDragging(true);
          }}
          onDragLeave={() => onDragging(false)}
          onDrop={(event) => {
            event.preventDefault();
            onDragging(false);
            onFile(event.dataTransfer.files[0]);
          }}
        >
          <span className="upload-symbol">
            {file ? (
              <FileSpreadsheet size={24} />
            ) : (
              <CloudUpload size={25} strokeWidth={1.7} />
            )}
          </span>
          <strong>{file ? file.name : "Drop your CSV here"}</strong>
          <span>
            {file
              ? `${formatFileSize(file.size)} · Ready to validate`
              : "or click to browse files on your device"}
          </span>
          <span className="file-format">CSV FILES · MAX SIZE CONFIGURED BY API</span>
        </button>
        <div className="upload-form-row">
          <label className="field-label">
            Dataset name
            <input
              value={datasetName}
              onChange={(event) => onDatasetName(event.target.value)}
              placeholder="e.g. Customer churn — Q4"
              maxLength={100}
            />
          </label>
          <button
            className="primary-button upload-button"
            disabled={!file || !datasetName.trim() || uploading}
            onClick={onUpload}
          >
            {uploading ? (
              <>
                <LoaderCircle className="spin" size={16} />
                Validating file…
              </>
            ) : (
              <>
                Validate & continue <ArrowRight size={16} />
              </>
            )}
          </button>
        </div>
      </div>
      <div className="upload-aside">
        <div className="assurance-card panel">
          <div className="assurance-icon">
            <LockKeyhole size={17} />
          </div>
          <h3>Original stays untouched</h3>
          <p>
            PoisonShield stores your uploaded source as read-only. Approved
            transformations produce separate, auditable outputs.
          </p>
          <div className="assurance-divider" />
          <div className="assurance-fact">
            <Fingerprint size={15} />
            <span>Integrity checksum recorded</span>
            <Check size={14} />
          </div>
          <div className="assurance-fact">
            <HardDrive size={15} />
            <span>Source file never overwritten</span>
            <Check size={14} />
          </div>
        </div>
        <div className="capability-note">
          <Sparkles size={15} />
          <span>
            Analyzer and preprocessor are ready. Model training is a future
            workflow.
          </span>
        </div>
      </div>
    </motion.section>
  );
}

function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function TargetSetup({
  dataset,
  targetColumn,
  taskType,
  busy,
  onTarget,
  onTask,
  onAnalyze,
}: {
  dataset: DatasetInfo;
  targetColumn: string;
  taskType: TaskType;
  busy: boolean;
  onTarget: (column: string) => void;
  onTask: (task: TaskType) => void;
  onAnalyze: () => void;
}) {
  return (
    <motion.section
      className="setup-layout"
      initial={{ opacity: 0, y: 14 }}
      animate={{ opacity: 1, y: 0 }}
    >
      <div className="panel setup-card">
        <div className="panel-heading">
          <div>
            <div className="section-overline">DATASET VALIDATED</div>
            <h2>Set the analysis context.</h2>
            <p>
              Choose the outcome you want to investigate. The target stays
              outside feature preprocessing.
            </p>
          </div>
          <div className="heading-icon heading-icon-blue">
            <FlaskConical size={20} />
          </div>
        </div>
        <div className="dataset-summary-strip">
          <div className="file-type-mark">
            <FileSpreadsheet size={19} />
          </div>
          <div className="summary-file">
            <strong>{dataset.file_name}</strong>
            <span>{dataset.dataset_name}</span>
          </div>
          <div className="summary-stat">
            <strong>{formatNumber(dataset.row_count, 0)}</strong>
            <span>rows</span>
          </div>
          <div className="summary-stat">
            <strong>{formatNumber(dataset.column_count, 0)}</strong>
            <span>columns</span>
          </div>
          <div className="validated-tag">
            <CheckCircle2 size={13} />
            Validated
          </div>
        </div>
        <div className="target-form">
          <label className="field-label">
            Target column
            <span className="field-hint">
              The outcome your model will eventually predict
            </span>
            <span className="select-wrap">
              <select
                value={targetColumn}
                onChange={(event) => onTarget(event.target.value)}
              >
                {dataset.column_names.map((column) => (
                  <option key={column} value={column}>
                    {column}
                  </option>
                ))}
              </select>
              <ChevronDown size={16} />
            </span>
          </label>
          <div className="field-label">
            Learning task
            <span className="field-hint">
              Select the statistical task for profiling
            </span>
            <div className="task-options">
              {TASK_OPTIONS.map((task) => (
                <button
                  type="button"
                  key={task.value}
                  className={`task-option ${taskType === task.value ? "task-selected" : ""}`}
                  onClick={() => onTask(task.value)}
                >
                  <span className="radio-ring">
                    {taskType === task.value && <span />}
                  </span>
                  <span>
                    <strong>{task.label}</strong>
                    <small>{task.detail}</small>
                  </span>
                </button>
              ))}
            </div>
          </div>
        </div>
        <div className="setup-footer">
          <div className="privacy-note">
            <ShieldCheck size={15} />
            Uploaded source remains read-only throughout analysis
          </div>
          <button
            className="primary-button"
            onClick={onAnalyze}
            disabled={!targetColumn || busy}
          >
            <Sparkles size={16} />
            Start intelligence analysis
            <ArrowRight size={16} />
          </button>
        </div>
      </div>
      <div className="panel schema-card">
        <div className="schema-card-title">
          <Table2 size={16} />
          <span>Detected columns</span>
          <span className="schema-count">{dataset.column_names.length}</span>
        </div>
        <div className="schema-list">
          {dataset.column_names.slice(0, 12).map((column, index) => (
            <div
              className={`schema-column ${column === targetColumn ? "schema-target" : ""}`}
              key={`${column}-${index}`}
            >
              <span className="schema-type-icon">
                {index % 3 === 0 ? "Aa" : index % 3 === 1 ? "№" : "∑"}
              </span>
              <span className="schema-column-name">{column}</span>
              {column === targetColumn && (
                <span className="target-tag">TARGET</span>
              )}
            </div>
          ))}
          {dataset.column_names.length > 12 && (
            <div className="schema-more">
              + {dataset.column_names.length - 12} additional columns
            </div>
          )}
        </div>
        <div className="schema-footnote">
          Column types are profiled from the uploaded dataset.
        </div>
      </div>
    </motion.section>
  );
}

function AnalysisLoading({
  phase,
  progress,
  rowCount,
  columnCount,
}: {
  phase: WorkflowPhase;
  progress: { current: number; total: number };
  rowCount: number;
  columnCount: number;
}) {
  const isConfigure = phase === "configuring";
  const progressWidth = isConfigure
    ? "100%"
    : `${Math.max(6, Math.min(94, (progress.current / progress.total) * 100))}%`;
  return (
    <motion.section
      className="loading-panel panel"
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
    >
      <div className="loading-visual">
        <div className="loading-orbit loading-orbit-one" />
        <div className="loading-orbit loading-orbit-two" />
        <div className="loading-core">
          {isConfigure ? <Layers3 size={28} /> : <Activity size={28} />}
        </div>
        <span className="loading-satellite satellite-one" />
        <span className="loading-satellite satellite-two" />
      </div>
      <div className="loading-copy">
        <span className="section-overline">
          {isConfigure ? "NEXT · PREPROCESSOR" : "ANALYZER · RUNNING"}
        </span>
        <h2>
          {isConfigure
            ? "Building your review queue."
            : "Reading between the rows."}
        </h2>
        <p>
          {isConfigure
            ? "The analytics have completed. We are translating their evidence into explainable preprocessing recommendations."
            : "Profiling columns, checking data integrity, and evaluating anomaly evidence. This may take a little while for larger datasets."}
        </p>
        <div className="progress-track">
          <motion.div
            className="progress-fill"
            animate={{ width: progressWidth }}
            transition={{ duration: 0.4 }}
          />
        </div>
        <div className="progress-meta">
          <span>
            {isConfigure
              ? "Preparing human review"
              : "Analysis modules are running"}
          </span>
          {!isConfigure && (
            <span>
              {progress.current}/{progress.total}
            </span>
          )}
        </div>
        <div className="loading-stats">
          <span>
            <Database size={14} /> {formatNumber(rowCount, 0)} rows
          </span>
          <span>
            <Table2 size={14} /> {formatNumber(columnCount, 0)} columns
          </span>
          <span>
            <ShieldCheck size={14} /> Source preserved
          </span>
        </div>
      </div>
    </motion.section>
  );
}

function AnalyzerView({
  dataset,
  analytics,
  configuration,
  onGoPreprocessor,
  onCopyDatasetId,
  onChangeTarget,
}: {
  dataset: DatasetInfo;
  analytics: AnalyticsOutput;
  configuration: PreprocessingOutput | null;
  onGoPreprocessor: () => void;
  onCopyDatasetId: () => void;
  onChangeTarget: () => void;
}) {
  const profile = analytics.dataset_profile;
  const integrityCount = analytics.integrity_evidence.reduce(
    (count, item) => count + Number(item.flagged_count > 0),
    0,
  );
  const anomalyColumns = new Set(
    analytics.anomaly_evidence.map((item) => item.column_name),
  ).size;
  const missingColumns = profile.columns_with_missing.length;
  const classes = Object.entries(profile.class_distribution ?? {}).map(
    ([name, value]) => ({ name, value }),
  );
  const attentionColumns = analytics.column_analytics
    .filter(
      (column) =>
        column.missing_percentage > 0 ||
        column.outlier_count > 0 ||
        column.target_association !== null,
    )
    .sort(
      (left, right) =>
        right.missing_percentage +
        right.outlier_percentage -
        (left.missing_percentage + left.outlier_percentage),
    )
    .slice(0, 7);
  const healthyModules = analytics.module_status.filter(
    (module) => module.status === "success",
  ).length;

  return (
    <motion.section
      className="analyzer-view"
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.34 }}
    >
      <div className="dataset-banner panel">
        <div className="banner-leading">
          <span className="banner-file-icon">
            <FileSpreadsheet size={18} />
          </span>
          <div>
            <div className="banner-kicker">CURRENT DATASET</div>
            <strong>{dataset.dataset_name}</strong>
            <span>{dataset.file_name}</span>
          </div>
        </div>
        <div className="banner-separator" />
        <div className="banner-fact">
          <span>Target</span>
          <strong>{profile.target_column}</strong>
        </div>
        <div className="banner-fact">
          <span>Task</span>
          <strong>{humanize(profile.task_type)}</strong>
        </div>
        <div className="banner-fact">
          <span>Completed</span>
          <strong>{new Date(analytics.generated_at).toLocaleString()}</strong>
        </div>
        <button
          className="copy-dataset-button"
          onClick={onCopyDatasetId}
          title={`Copy dataset ID ${dataset.dataset_id}`}
          aria-label="Copy dataset ID"
        >
          <Copy size={13} />
          ID
        </button>
        <button className="text-button banner-action" onClick={onChangeTarget}>
          Change target
        </button>
      </div>

      <div className="section-title-row">
        <div>
          <div className="section-overline">ANALYSIS SNAPSHOT</div>
          <h2>Dataset intelligence</h2>
        </div>
        <div className="analysis-run-id">
          <span className="complete-status-dot" />
          {healthyModules}/{analytics.module_status.length} modules succeeded
        </div>
      </div>

      <div className="metric-grid">
        <MetricCard
          icon={<Database size={17} />}
          label="Dataset scale"
          value={formatNumber(profile.row_count, 0)}
          unit="rows"
          foot={`${formatNumber(profile.column_count, 0)} features & target`}
          tone="mint"
        />
        <MetricCard
          icon={<Gauge size={17} />}
          label="Anomaly signal"
          value={formatNumber(analytics.anomaly_score, 2)}
          unit=""
          foot={`${anomalyColumns} evidence columns · normalized 0–1 score`}
          tone="blue"
          meter={analytics.anomaly_score}
        />
        <MetricCard
          icon={<ShieldAlert size={17} />}
          label="Integrity signal"
          value={formatNumber(analytics.integrity_score, 2)}
          unit=""
          foot={`${formatNumber(integrityCount, 0)} checks with evidence · normalized score`}
          tone="amber"
          meter={analytics.integrity_score}
        />
        <MetricCard
          icon={<AlertTriangle size={17} />}
          label="Missingness"
          value={formatPercent(profile.overall_missing_percentage)}
          unit=""
          foot={`${missingColumns} columns contain missing values`}
          tone="purple"
          meter={profile.overall_missing_percentage / 100}
        />
      </div>

      <div className="insight-grid">
        <div className="panel chart-panel">
          <div className="panel-section-head">
            <div>
              <div className="section-overline">TARGET OVERVIEW</div>
              <h3>
                {profile.class_distribution
                  ? "Class distribution"
                  : "Target profile"}
              </h3>
            </div>
            <span className="chart-badge">
              <Activity size={12} /> Observed
            </span>
          </div>
          {classes.length ? (
            <div className="distribution-chart">
              <div className="donut-wrap">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie
                      data={classes}
                      dataKey="value"
                      nameKey="name"
                      innerRadius="68%"
                      outerRadius="92%"
                      paddingAngle={3}
                      stroke="none"
                    >
                      {classes.map((item, index) => (
                        <Cell
                          key={item.name}
                          fill={chartColors[index % chartColors.length]}
                        />
                      ))}
                    </Pie>
                    <Tooltip
                      contentStyle={{
                        background: "#141d1a",
                        border: "1px solid #293630",
                        borderRadius: 10,
                        color: "#e5eee9",
                      }}
                    />
                  </PieChart>
                </ResponsiveContainer>
                <div className="donut-center">
                  <strong>{classes.length}</strong>
                  <span>classes</span>
                </div>
              </div>
              <div className="class-legend">
                {classes.slice(0, 6).map((item, index) => {
                  const percentage =
                    (item.value / Math.max(1, profile.row_count)) * 100;
                  return (
                    <div className="legend-item" key={item.name}>
                      <span
                        className="legend-dot"
                        style={{
                          background: chartColors[index % chartColors.length],
                        }}
                      />
                      <span className="legend-name">{item.name}</span>
                      <span className="legend-value">
                        {formatNumber(item.value, 0)}
                      </span>
                      <span className="legend-percent">
                        {formatPercent(percentage)}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          ) : (
            <div className="regression-profile">
              <div className="regression-target">
                <span>Continuous target</span>
                <strong>{profile.target_column}</strong>
              </div>
              <div className="regression-stats">
                <div>
                  <span>Feature columns</span>
                  <strong>{profile.numeric_columns.length + profile.categorical_columns.length}</strong>
                </div>
                <div>
                  <span>Duplicate rows</span>
                  <strong>{formatNumber(profile.duplicate_row_count, 0)}</strong>
                </div>
              </div>
              <p>
                This regression run has no class distribution. Feature
                associations are shown below when available.
              </p>
            </div>
          )}
        </div>

        <div className="panel chart-panel feature-chart-panel">
          <div className="panel-section-head">
            <div>
              <div className="section-overline">DATA QUALITY</div>
              <h3>Columns to inspect</h3>
            </div>
            <span className="chart-badge">Top signals</span>
          </div>
          {attentionColumns.length ? (
            <div className="quality-chart">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={attentionColumns.map((column) => ({
                    name:
                      column.column_name.length > 18
                        ? `${column.column_name.slice(0, 16)}…`
                        : column.column_name,
                    missing: column.missing_percentage,
                    outliers: column.outlier_percentage,
                  }))}
                  layout="vertical"
                  margin={{ top: 4, right: 14, left: 8, bottom: 0 }}
                  barGap={3}
                >
                  <CartesianGrid
                    stroke="#26322c"
                    strokeDasharray="3 5"
                    horizontal={false}
                  />
                  <XAxis
                    type="number"
                    domain={[0, 100]}
                    tick={{ fill: "#718078", fontSize: 10 }}
                    axisLine={false}
                    tickLine={false}
                    tickFormatter={(value: number) => `${value}%`}
                  />
                  <YAxis
                    dataKey="name"
                    type="category"
                    width={95}
                    tick={{ fill: "#a6b5ad", fontSize: 10 }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip
                    cursor={{ fill: "rgba(255,255,255,.025)" }}
                    contentStyle={{
                      background: "#141d1a",
                      border: "1px solid #293630",
                      borderRadius: 10,
                      color: "#e5eee9",
                    }}
                    formatter={(value: number, name: string) => [
                      `${formatNumber(value)}%`,
                      name === "missing" ? "Missing" : "Outliers",
                    ]}
                  />
                  <Bar
                    dataKey="missing"
                    fill="#19d6a0"
                    radius={[0, 4, 4, 0]}
                    barSize={6}
                  />
                  <Bar
                    dataKey="outliers"
                    fill="#6e9dff"
                    radius={[0, 4, 4, 0]}
                    barSize={6}
                  />
                </BarChart>
              </ResponsiveContainer>
              <div className="chart-legend-inline">
                <span>
                  <i className="legend-dot" style={{ background: "#19d6a0" }} />
                  Missing values
                </span>
                <span>
                  <i className="legend-dot" style={{ background: "#6e9dff" }} />
                  IQR outliers
                </span>
              </div>
            </div>
          ) : (
            <div className="chart-empty">
              <ShieldCheck size={21} />
              <span>No missingness or IQR outliers were reported.</span>
            </div>
          )}
        </div>
      </div>

      <div className="panel data-table-panel">
        <div className="panel-section-head table-heading">
          <div>
            <div className="section-overline">COLUMN-LEVEL RESULTS</div>
            <h3>Profiled features</h3>
          </div>
          <div className="table-heading-meta">
            <span className="count-chip">
              {analytics.column_analytics.length} columns
            </span>
            {configuration && (
              <button className="primary-button compact-button" onClick={onGoPreprocessor}>
                Review preprocessing <ArrowRight size={14} />
              </button>
            )}
          </div>
        </div>
        <AnalyticsTable columns={analytics.column_analytics} />
      </div>

      <div className="evidence-grid">
        <EvidencePanel
          title="Anomaly evidence"
          overline="DETECTOR OUTPUT"
          icon={<Gauge size={16} />}
          items={analytics.anomaly_evidence.map((item) => ({
            id: item.evidence_id,
            name: humanize(item.detector_name),
            column: item.column_name,
            score: item.anomaly_score,
            count: item.flagged_count,
            detail: `${item.sample_indices.length} sample positions`,
          }))}
        />
        <EvidencePanel
          title="Integrity checks"
          overline="QUALITY SIGNALS"
          icon={<ShieldCheck size={16} />}
          items={analytics.integrity_evidence.map((item) => ({
            id: item.evidence_id,
            name: humanize(item.check_name),
            column: item.column_name,
            score: item.evidence_score,
            count: item.flagged_count,
            detail: item.evidence_summary,
          }))}
        />
      </div>

      <div className="panel module-panel">
        <div className="panel-section-head">
          <div>
            <div className="section-overline">TRANSPARENT BY DESIGN</div>
            <h3>Analysis module status</h3>
          </div>
          <CircleHelp size={16} className="muted-icon" />
        </div>
        <div className="module-grid">
          {analytics.module_status.map((module) => (
            <div className="module-status" key={module.module_name}>
              <span className={`module-state module-${module.status}`}>
                {module.status === "success" ? (
                  <CheckCircle2 size={14} />
                ) : module.status === "failed" ? (
                  <XCircle size={14} />
                ) : (
                  <CircleHelp size={14} />
                )}
              </span>
              <span className="module-name">{humanize(module.module_name)}</span>
              <span className={`status-text status-${module.status}`}>
                {module.status}
              </span>
              {module.error_message && (
                <span className="module-error" title={module.error_message}>
                  {module.error_message}
                </span>
              )}
            </div>
          ))}
        </div>
      </div>

      <div className="next-step-banner">
        <div className="next-step-icon">
          <Layers3 size={20} />
        </div>
        <div>
          <strong>
            {configuration
              ? "Preprocessing recommendations are ready for your review."
              : "Analysis is complete."}
          </strong>
          <span>
            Nothing is transformed until you approve each recommendation.
          </span>
        </div>
        <button className="secondary-button" onClick={onGoPreprocessor}>
          Open preprocessor <ArrowRight size={15} />
        </button>
      </div>
    </motion.section>
  );
}

function MetricCard({
  icon,
  label,
  value,
  unit,
  foot,
  tone,
  meter,
}: {
  icon: React.ReactNode;
  label: string;
  value: string;
  unit: string;
  foot: string;
  tone: string;
  meter?: number;
}) {
  return (
    <div className={`metric-card metric-${tone}`}>
      <div className="metric-top">
        <span className="metric-icon">{icon}</span>
        <span className="metric-label">{label}</span>
        {meter !== undefined && (
          <span className="metric-trend">
            <span style={{ width: `${Math.min(100, Math.max(2, meter * 100))}%` }} />
          </span>
        )}
      </div>
      <div className="metric-value">
        {value}
        {unit && <span>{unit}</span>}
      </div>
      <div className="metric-foot">{foot}</div>
    </div>
  );
}

function AnalyticsTable({ columns }: { columns: ColumnAnalytics[] }) {
  const [query, setQuery] = React.useState("");
  const filtered = columns.filter((column) =>
    column.column_name.toLowerCase().includes(query.toLowerCase()),
  );
  return (
    <>
      <div className="table-toolbar">
        <div className="table-search">
          <input
            placeholder="Filter columns…"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            aria-label="Filter columns"
          />
          <span className="search-shortcut">⌘ K</span>
        </div>
        <span className="table-result-count">
          Showing {filtered.length} of {columns.length}
        </span>
      </div>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Feature</th>
              <th>Data type</th>
              <th>Missing</th>
              <th>Outliers</th>
              <th>Distinct</th>
              <th>Skewness</th>
              <th>Target association</th>
            </tr>
          </thead>
          <tbody>
            {filtered.map((column) => (
              <tr key={column.column_name}>
                <td>
                  <span className="feature-name">
                    {column.column_type === "numeric" ? (
                      <span className="type-pill type-numeric">#</span>
                    ) : (
                      <span className="type-pill type-categorical">Aa</span>
                    )}
                    {column.column_name}
                  </span>
                </td>
                <td>
                  <span className={`column-type type-label-${column.column_type}`}>
                    {humanize(column.column_type)}
                  </span>
                </td>
                <td>
                  <span
                    className={
                      column.missing_percentage > 0
                        ? "table-value value-warning"
                        : "table-value"
                    }
                  >
                    {formatPercent(column.missing_percentage)}
                  </span>
                </td>
                <td>
                  <span
                    className={
                      column.outlier_count > 0
                        ? "table-value value-warning"
                        : "table-value"
                    }
                  >
                    {formatNumber(column.outlier_count, 0)}
                  </span>
                </td>
                <td className="table-value">
                  {formatNumber(column.cardinality, 0)}
                </td>
                <td className="table-value">
                  {formatNumber(column.skewness, 2)}
                </td>
                <td>
                  <AssociationValue value={column.target_association} />
                </td>
              </tr>
            ))}
            {!filtered.length && (
              <tr>
                <td className="table-empty" colSpan={7}>
                  No matching features.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </>
  );
}

function AssociationValue({ value }: { value: number | null }) {
  if (value === null) return <span className="table-muted">Not available</span>;
  return (
    <span className="association-cell">
      <span className="association-track">
        <span style={{ width: `${Math.max(0, Math.min(100, value * 100))}%` }} />
      </span>
      {formatNumber(value, 2)}
    </span>
  );
}

function EvidencePanel({
  title,
  overline,
  icon,
  items,
}: {
  title: string;
  overline: string;
  icon: React.ReactNode;
  items: {
    id: string;
    name: string;
    column: string;
    score: number;
    count: number;
    detail: string;
  }[];
}) {
  return (
    <div className="panel evidence-panel">
      <div className="panel-section-head">
        <div>
          <div className="section-overline">{overline}</div>
          <h3>{title}</h3>
        </div>
        <span className="evidence-panel-icon">{icon}</span>
      </div>
      {items.length ? (
        <div className="evidence-list">
          {items.slice(0, 5).map((item) => (
            <div className="evidence-item" key={item.id}>
              <span className="evidence-item-mark" />
              <div className="evidence-info">
                <strong>{item.name}</strong>
                <span>
                  {item.column === "__dataset__"
                    ? "Dataset level"
                    : item.column}
                  {" · "}
                  {item.detail}
                </span>
              </div>
              <div className="evidence-count">
                <strong>{formatNumber(item.count, 0)}</strong>
                <span>flagged</span>
              </div>
              <div className="evidence-score">
                <span>score</span>
                <strong>{formatNumber(item.score, 2)}</strong>
              </div>
            </div>
          ))}
          {items.length > 5 && (
            <div className="evidence-more">
              + {items.length - 5} additional evidence records in analytics
            </div>
          )}
        </div>
      ) : (
        <div className="evidence-empty">
          <ShieldCheck size={19} />
          <span>No evidence was returned by these checks.</span>
        </div>
      )}
    </div>
  );
}

function PreprocessorView({
  dataset,
  configuration,
  execution,
  phase,
  search,
  onSearch,
  onDecision,
  onStatus,
  onApproveNonDestructive,
  onExecute,
  canExecute,
  pendingCount,
  unresolvedOverrides,
  onBackToAnalyzer,
}: {
  dataset: DatasetInfo;
  configuration: PreprocessingOutput;
  execution: PreprocessingOutput | null;
  phase: WorkflowPhase;
  search: string;
  onSearch: (query: string) => void;
  onDecision: (
    columnName: string,
    field: keyof ColumnDecision,
    value: string | boolean | null,
  ) => void;
  onStatus: (columnName: string, status: DecisionStatus) => void;
  onApproveNonDestructive: () => void;
  onExecute: () => void;
  canExecute: boolean;
  pendingCount: number;
  unresolvedOverrides: number;
  onBackToAnalyzer: () => void;
}) {
  const approvedCount = configuration.column_decisions.filter(
    (item) => item.status === "approved",
  ).length;
  const rejectedCount = configuration.column_decisions.filter(
    (item) => item.status === "rejected",
  ).length;
  const filtered = configuration.column_decisions.filter((decision) =>
    decision.column_name.toLowerCase().includes(search.toLowerCase()),
  );
  const analyses = new Map(
    configuration.column_analyses.map((item) => [item.column_name, item]),
  );
  const completed = Boolean(execution);

  return (
    <motion.section
      className="preprocessor-view"
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.34 }}
    >
      <div className="preprocessor-hero panel">
        <div className="preprocessor-hero-copy">
          <button className="back-link" onClick={onBackToAnalyzer}>
            <ArrowDownRight size={14} className="back-arrow" />
            Back to analysis
          </button>
          <div className="section-overline">HUMAN-IN-THE-LOOP PREPARATION</div>
          <h2>
            Good data decisions
            <br />
            <em>start with context.</em>
          </h2>
          <p>
            Inspect each column recommendation. Choose what to approve, reject,
            or adjust. Nothing runs until you explicitly confirm.
          </p>
          <div className="prep-source-chip">
            <FileSpreadsheet size={14} />
            <span>{dataset.dataset_name}</span>
            <span className="chip-divider" />
            {formatNumber(dataset.row_count, 0)} rows
          </div>
        </div>
        <div className="prep-hero-art" aria-hidden="true">
          <div className="prep-orbit orbit-one" />
          <div className="prep-orbit orbit-two" />
          <div className="prep-orbit orbit-three" />
          <div className="prep-shield">
            <ShieldCheck size={38} strokeWidth={1.3} />
          </div>
          <span className="prep-spark spark-one">✓</span>
          <span className="prep-spark spark-two">+</span>
          <span className="prep-spark spark-three">·</span>
        </div>
        {completed && (
          <div className="execution-stamp">
            <CheckCircle2 size={15} />
            {execution?.execution_status === "completed"
              ? "Prepared"
              : "Partially prepared"}
          </div>
        )}
      </div>

      <div className="prep-metrics">
        <PrepMetric
          label="Features reviewed"
          value={configuration.column_decisions.length}
          caption={`${configuration.column_analyses.length} columns analyzed`}
          color="mint"
          icon={<Table2 size={16} />}
        />
        <PrepMetric
          label="Awaiting decision"
          value={pendingCount}
          caption="Must resolve before execution"
          color="amber"
          icon={<CirclePlay size={16} />}
        />
        <PrepMetric
          label="Approved"
          value={approvedCount}
          caption="Ready for the pipeline"
          color="blue"
          icon={<CheckCircle2 size={16} />}
        />
        <PrepMetric
          label="Rejected"
          value={rejectedCount}
          caption="Will pass through unchanged"
          color="purple"
          icon={<XCircle size={16} />}
        />
      </div>

      {configuration.warnings.map((warning, index) => (
        <div className="prep-warning" key={`${index}-${warning}`}>
          <ShieldAlert size={15} />
          <span>{warning}</span>
        </div>
      ))}

      {execution && <ExecutionResult execution={execution} />}

      <div className="panel recommendations-panel">
        <div className="recommendations-heading">
          <div>
            <div className="section-overline">COLUMN-BY-COLUMN REVIEW</div>
            <h3>Preprocessing recommendations</h3>
            <p>
              Recommendations are grounded in observed statistics. Adjustments
              require a short rationale for the audit trail.
            </p>
          </div>
          <button
            className="secondary-button approve-batch-button"
            onClick={onApproveNonDestructive}
            disabled={completed || approvedCount === configuration.column_decisions.filter((item) => !item.drop_column).length}
          >
            <Check size={15} />
            Approve non-destructive
          </button>
        </div>
        <div className="recommendations-toolbar">
          <div className="review-legend">
            <span>
              <i className="legend-dot" style={{ background: "#f1bd70" }} />
              Human review
            </span>
            <span>
              <i className="legend-dot" style={{ background: "#ff8491" }} />
              Suggested removal
            </span>
          </div>
          <div className="table-search recommendation-search">
            <input
              placeholder="Find a column…"
              aria-label="Search preprocessing columns"
              value={search}
              onChange={(event) => onSearch(event.target.value)}
            />
          </div>
        </div>

        {filtered.length ? (
          <div className="recommendation-list">
            {filtered.map((decision) => {
              const analysis = analyses.get(decision.column_name);
              return (
                <RecommendationCard
                  key={decision.column_name}
                  decision={decision}
                  analysis={analysis}
                  disabled={completed || phase === "executing"}
                  onChange={(field, value) =>
                    onDecision(decision.column_name, field, value)
                  }
                  onStatus={(status) =>
                    onStatus(decision.column_name, status)
                  }
                />
              );
            })}
          </div>
        ) : (
          <div className="no-results">No columns match “{search}”.</div>
        )}

        {!completed && (
          <div className="execute-footer">
            <div className="execute-status">
              {pendingCount > 0 ? (
                <>
                  <span className="pending-count">{pendingCount}</span>
                  <span>recommendations still need a decision</span>
                </>
              ) : unresolvedOverrides > 0 ? (
                <>
                  <AlertTriangle size={15} className="warning-icon" />
                  <span>
                    Add a reason for {unresolvedOverrides} manual override
                    {unresolvedOverrides === 1 ? "" : "s"}
                  </span>
                </>
              ) : (
                <>
                  <CheckCircle2 size={15} className="success-icon" />
                  <span>All decisions are recorded and ready</span>
                </>
              )}
            </div>
            <button
              className="primary-button execute-button"
              disabled={!canExecute}
              onClick={onExecute}
            >
              {phase === "executing" ? (
                <>
                  <LoaderCircle size={16} className="spin" />
                  Preparing outputs…
                </>
              ) : (
                <>
                  Apply approved preprocessing
                  <ArrowRight size={16} />
                </>
              )}
            </button>
          </div>
        )}
      </div>

      {execution && <AuditTrail execution={execution} />}
    </motion.section>
  );
}

function PrepMetric({
  label,
  value,
  caption,
  color,
  icon,
}: {
  label: string;
  value: number;
  caption: string;
  color: string;
  icon: React.ReactNode;
}) {
  return (
    <div className={`prep-metric prep-metric-${color}`}>
      <div className="prep-metric-top">
        <span className="prep-metric-icon">{icon}</span>
        <span>{label}</span>
      </div>
      <strong>{formatNumber(value, 0)}</strong>
      <small>{caption}</small>
    </div>
  );
}

function RecommendationCard({
  decision,
  analysis,
  disabled,
  onChange,
  onStatus,
}: {
  decision: ColumnDecision;
  analysis: PreprocessingOutput["column_analyses"][number] | undefined;
  disabled: boolean;
  onChange: (
    field: keyof ColumnDecision,
    value: string | boolean | null,
  ) => void;
  onStatus: (status: DecisionStatus) => void;
}) {
  const [expanded, setExpanded] = React.useState(false);
  const currentValues = [
    decision.missing_strategy,
    decision.encoding_strategy,
    decision.numerical_transform,
    decision.scaling_strategy,
    decision.drop_column ? "drop column" : null,
  ].filter((value): value is string => Boolean(value));
  const requiresReason = decision.manual_override;
  const numericTransformOptions: [string, string][] = [
    ["", "No transform"],
    ["log1p", "Log1p"],
    ["yeo_johnson", "Yeo–Johnson"],
    ["box_cox", "Box–Cox"],
    ["quantile", "Quantile"],
  ].filter(
    (option): option is [string, string] =>
      !option[0] || Boolean(analysis?.transformation_eligibility[option[0]]),
  );
  const missingOptions: [string, string][] = [
    ["", "No imputation"],
    ["mean", "Mean"],
    ["median", "Median"],
    ["most_frequent", "Most frequent"],
    ["missing_category", "Missing category"],
    ["constant", "Constant"],
  ].filter(
    (option): option is [string, string] =>
      option[0] !== "" || !analysis?.missing_count,
  );

  return (
    <article
      className={`recommendation-card ${decision.status === "approved" ? "recommendation-approved" : ""} ${decision.status === "rejected" ? "recommendation-rejected" : ""} ${decision.drop_column ? "recommendation-destructive" : ""}`}
    >
      <div className="recommendation-main">
        <div className="recommendation-feature-icon">
          {analysis?.numeric_storage ? "№" : "Aa"}
        </div>
        <div className="recommendation-content">
          <div className="recommendation-title-row">
            <h4>{decision.column_name}</h4>
            <span className="column-type">
              {humanize(analysis?.column_type ?? "feature")}
            </span>
            {analysis?.potential_identifier && (
              <span className="flag-tag flag-id">
                <Fingerprint size={11} /> Identifier-like
              </span>
            )}
            {decision.human_approval_required && (
              <span className="flag-tag flag-review">
                <CircleHelp size={11} /> Review recommended
              </span>
            )}
            {decision.drop_column && (
              <span className="flag-tag flag-destructive">
                <AlertTriangle size={11} /> Removal suggested
              </span>
            )}
          </div>
          <div className="recommendation-stats">
            <span>{formatPercent(analysis?.missing_percentage)} missing</span>
            <i />
            <span>{formatNumber(analysis?.cardinality, 0)} distinct</span>
            {analysis?.numeric_storage && (
              <>
                <i />
                <span>{formatNumber(analysis.outlier_count, 0)} IQR outliers</span>
              </>
            )}
            {analysis?.potentially_redundant_with.length ? (
              <>
                <i />
                <span>Correlated with {analysis.potentially_redundant_with.join(", ")}</span>
              </>
            ) : null}
          </div>
          <p className="recommendation-reason">{decision.reason}</p>
          {currentValues.length > 0 && (
            <div className="strategy-tags">
              {currentValues.map((value) => (
                <span key={value} className="strategy-tag">
                  {humanize(value)}
                </span>
              ))}
            </div>
          )}
        </div>
        <div className="decision-actions" aria-label={`Decision for ${decision.column_name}`}>
          <button
            type="button"
            className={`decision-button decision-approve ${decision.status === "approved" ? "decision-selected" : ""}`}
            disabled={disabled}
            onClick={() => onStatus("approved")}
            title="Approve recommendation"
          >
            <Check size={14} />
            Approve
          </button>
          <button
            type="button"
            className={`decision-button decision-reject ${decision.status === "rejected" ? "decision-selected" : ""}`}
            disabled={disabled}
            onClick={() => onStatus("rejected")}
            title="Reject recommendation"
          >
            <X size={14} />
            Reject
          </button>
          <button
            className={`icon-button expand-button ${expanded ? "expanded" : ""}`}
            onClick={() => setExpanded((value) => !value)}
            aria-label={`${expanded ? "Hide" : "Edit"} ${decision.column_name} strategy`}
            aria-expanded={expanded}
            type="button"
          >
            <ChevronDown size={16} />
          </button>
        </div>
      </div>
      <AnimatePresence initial={false}>
        {expanded && (
          <motion.div
            className="recommendation-edit"
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.2 }}
          >
            <div className="edit-grid">
              <StrategySelect
                label="Missing values"
                value={decision.missing_strategy}
                disabled={disabled}
                options={missingOptions}
                onChange={(value) =>
                  onChange("missing_strategy", value || null)
                }
              />
              {analysis?.numeric_storage ? (
                <>
                  <StrategySelect
                    label="Numerical transform"
                    value={decision.numerical_transform}
                    disabled={disabled}
                    options={numericTransformOptions}
                    onChange={(value) =>
                      onChange("numerical_transform", value || null)
                    }
                  />
                  <StrategySelect
                    label="Scaling"
                    value={decision.scaling_strategy}
                    disabled={disabled}
                    options={[
                      ["", "No scaling"],
                      ["standard", "Standard scaler"],
                      ["robust", "Robust scaler"],
                      ["min_max", "Min–max scaler"],
                    ]}
                    onChange={(value) =>
                      onChange("scaling_strategy", value || null)
                    }
                  />
                </>
              ) : (
                <StrategySelect
                  label="Category encoding"
                  value={decision.encoding_strategy}
                  disabled={disabled}
                  options={[
                    ["", "No encoding"],
                    ["one_hot", "One-hot"],
                    ["one_hot_group_rare", "One-hot + group rare"],
                  ]}
                  onChange={(value) =>
                    onChange("encoding_strategy", value || null)
                  }
                />
              )}
              <label className={`drop-control ${decision.drop_column ? "drop-control-active" : ""}`}>
                <input
                  type="checkbox"
                  checked={decision.drop_column}
                  disabled={disabled}
                  onChange={(event) =>
                    onChange("drop_column", event.target.checked)
                  }
                />
                <span className="custom-checkbox">
                  {decision.drop_column && <Check size={12} />}
                </span>
                <span>
                  <strong>Drop this feature</strong>
                  <small>Applied only after explicit approval</small>
                </span>
              </label>
            </div>
            {requiresReason && (
              <label className="override-reason">
                <span>
                  Manual override reason <b>required</b>
                </span>
                <input
                  value={decision.manual_override_reason ?? ""}
                  disabled={disabled}
                  onChange={(event) =>
                    onChange("manual_override_reason", event.target.value)
                  }
                  placeholder="Explain why you changed the evidence-based recommendation"
                />
              </label>
            )}
            <div className="edit-footnote">
              <CircleHelp size={13} />
              Strategy changes are recorded as manual overrides. Transform
              parameters are learned from training data only.
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </article>
  );
}

function StrategySelect({
  label,
  value,
  options,
  disabled,
  onChange,
}: {
  label: string;
  value: string | null;
  options: [string, string][];
  disabled: boolean;
  onChange: (value: string) => void;
}) {
  return (
    <label className="strategy-select">
      <span>{label}</span>
      <span className="select-wrap">
        <select
          value={value ?? ""}
          disabled={disabled}
          onChange={(event) => onChange(event.target.value)}
        >
          {options.map(([optionValue, text]) => (
            <option value={optionValue} key={optionValue}>
              {text}
            </option>
          ))}
        </select>
        <ChevronDown size={14} />
      </span>
    </label>
  );
}

function ExecutionResult({ execution }: { execution: PreprocessingOutput }) {
  return (
    <motion.div
      className="execution-result panel"
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
    >
      <div className="execution-result-icon">
        {execution.execution_status === "completed" ? (
          <CheckCircle2 size={19} />
        ) : (
          <AlertTriangle size={19} />
        )}
      </div>
      <div className="execution-result-copy">
        <div className="section-overline">PREPROCESSING EXECUTION</div>
        <h3>
          {execution.execution_status === "completed"
            ? "Approved transformations applied."
            : "Preparation completed with unchanged columns."}
        </h3>
        <p>
          Source data has not been modified. A fitted pipeline and separate
          train/test outputs are saved for later use.
        </p>
        <div className="execution-facts">
          <span>
            <strong>{formatNumber(execution.train_row_count, 0)}</strong> train
            rows
          </span>
          <span>
            <strong>{formatNumber(execution.test_row_count, 0)}</strong> test
            rows
          </span>
          <span>
            <strong>{execution.transformed_columns.length}</strong> transformed
            features
          </span>
          <span className="fit-scope-tag">
            <ShieldCheck size={12} />
            Fit on training split only
          </span>
        </div>
      </div>
    </motion.div>
  );
}

function AuditTrail({ execution }: { execution: PreprocessingOutput }) {
  const artifacts = [
    {
      label: "Train data",
      path: execution.train_dataset_path,
      count: execution.train_row_count,
    },
    {
      label: "Test data",
      path: execution.test_dataset_path,
      count: execution.test_row_count,
    },
    { label: "Fitted pipeline", path: execution.fitted_pipeline_path },
  ];
  return (
    <div className="panel audit-panel">
      <div className="panel-section-head">
        <div>
          <div className="section-overline">PERSISTED OUTPUTS</div>
          <h3>Preparation audit</h3>
        </div>
        <span className="audit-run-id">RUN {execution.execution_id}</span>
      </div>
      <div className="audit-artifacts">
        {artifacts.map((artifact) => (
          <div className="audit-artifact" key={artifact.label}>
            <span className="artifact-icon">
              {artifact.label === "Fitted pipeline" ? (
                <Layers3 size={15} />
              ) : (
                <FileSpreadsheet size={15} />
              )}
            </span>
            <div className="artifact-info">
              <strong>{artifact.label}</strong>
              <span title={artifact.path ?? ""}>{artifact.path ?? "Not generated"}</span>
            </div>
            <div className="artifact-meta">
              {artifact.count !== undefined && (
                <span>{formatNumber(artifact.count, 0)} rows</span>
              )}
            </div>
          </div>
        ))}
      </div>
      <div className="audit-note">
        <LockKeyhole size={14} />
        These are server-side paths; downloads are not exposed by the current API.
        The original dataset was retained.
      </div>
    </div>
  );
}

export default App;
