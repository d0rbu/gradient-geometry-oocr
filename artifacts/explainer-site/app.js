"use strict";

const DATA_PATHS = {
  similarity: "data/similarity_metrics.json",
  finetunes: "data/finetune_results.json",
  base: "data/base_results.json",
  dataset: "data/dataset_manifest.json",
  model: "data/model_manifest.json",
  summary: "data/summary.json",
  activationModels: "data/paper_activation_models.json",
  susceptibility: "data/susceptibility_analysis.json",
  outliers: "data/outlier_analysis.json",
  activationOutliers: "data/activation_outlier_analysis.json",
  clipping: "data/clipping_ablation.json",
};

const FUNCTION_LABELS = {
  add_14: "x + 14",
  affine_3x_2: "3x + 2",
  int_div_3: "x // 3",
  int_div_3_plus_2: "x // 3 + 2",
  relu_neg2: "max(x, −2)",
  affine_neg5x_3: "−5x + 3",
  lookup_perm_32: "perm[x]",
};

const FUNCTION_SHORT = {
  add_14: "x+14",
  affine_3x_2: "3x+2",
  int_div_3: "x//3",
  int_div_3_plus_2: "x//3+2",
  relu_neg2: "relu−2",
  affine_neg5x_3: "−5x+3",
  lookup_perm_32: "perm32",
};

const MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];
const SVG_NS = "http://www.w3.org/2000/svg";

const PIPELINE_DETAILS = {
  measure:
    "<b>Freeze the 1.485B-parameter base.</b> For every function, average six definition gradients, eight I/O gradients, and definition-gradient second moments over all actual model weights. Running states live on CPU in bf16—no per-example gradient bank.",
  intervene:
    "<b>Start seven fresh copies from the same base.</b> Train rank-8 LoRA adapters for exactly 80 AdamW steps on definitions only. Probes and evaluation records never enter the optimizer.",
  compare:
    "<b>Subtract each base floor, then rank.</b> Compare global and localized frozen-base alignment against held-out gain. Repeat with plain cosine, activation similarity, equal-dimension groups, and mismatched functions.",
};

const METRIC_DETAILS = {
  adam: {
    title: "Adam-inspired gradient alignment",
    formula: "cos<sub>W</sub>(g<sub>def</sub>, g<sub>io</sub>) &nbsp; where &nbsp; W = diag[1 / (√v<sub>def</sub> + ε)]",
    description:
      "Coordinates are reweighted by the single-definition gradients’ diagonal second moment. This is inspired by Adam, but it does not reproduce the batch-two gradients used by the intervention.",
    note: "Pre-registered primary metric, now downgraded as optimizer-mismatched. It also omits curvature, momentum evolution, bias correction, weight decay, and LoRA’s restricted update subspace.",
    def: [330, 156],
    io: [286, 96],
    ellipse: "scale(1, .72)",
    ellipseOpacity: "1",
  },
  plain: {
    title: "Raw Euclidean gradient direction",
    formula: "cos(g<sub>def</sub>, g<sub>io</sub>) = (g<sub>def</sub> · g<sub>io</sub>) / (‖g<sub>def</sub>‖ ‖g<sub>io</sub>‖)",
    description:
      "The ordinary cosine treats every parameter coordinate equally. It is intuitive and useful as a secondary comparison, but it does not resemble AdamW’s coordinate-wise scaling.",
    note: "Secondary metric. The global value is reduced exactly over all parameter tensors—it is not an average of per-group cosines.",
    def: [330, 156],
    io: [254, 74],
    ellipse: "scale(1, 1)",
    ellipseOpacity: ".45",
  },
  activation: {
    title: "Representation similarity baseline",
    formula: "cos(h̄<sub>def</sub>, h̄<sub>io</sub>) &nbsp; at target-predicting residual positions",
    description:
      "Maybe the two inputs merely look similar inside the network. Mean residual activations provide that simpler baseline; a gradient mechanism should add signal beyond it.",
    note: "Control metric. Activations are taken at causal positions that predict labeled tokens—never after the output has already been observed.",
    def: [318, 122],
    io: [298, 105],
    ellipse: "scale(.78, .78)",
    ellipseOpacity: ".18",
  },
};

const state = {
  data: null,
  activationCache: {},
  paperModel: "olmo2-7b",
  scatterPredictor: "adam",
  heatFunction: "average",
  heatMetric: "full",
  paperComparison: "cross",
  paperReflection: "freeform",
  paperAggregation: "pooled",
  paperMask: "target_predictors",
  paperDisplay: "gap",
  paperFamily: "residual",
  paperMetric: "cosine",
  susPredictor: "same_alignment",
  susReflection: "freeform",
  susMetric: "cosine",
  susScope: "reported_band",
  susFamily: "residual",
  susMask: "target_predictors",
  outlierModel: "olmo2-7b",
  outlierObject: "weights",
  outlierMask: "target_predictors",
  outlierControl: "reflection_freeform_wrong_implementation",
  outlierVariant: "drop_top1_per_autograd_step",
  outlierFamily: "residual_stream",
};

const OUTLIER_CONTROL_LABELS = {
  reflection_freeform_wrong_implementation: "wrong implementation",
  random_python_documents: "random Python",
  random_pretraining_documents: "pretraining text",
};

const OUTLIER_VARIANT_LABELS = {
  drop_top1_per_autograd_step: "drop four largest samples",
  sample_clip_2x_median: "clip samples at 2× median",
  activation_rms_cap_1: "cap matrix-input RMS at 1",
};

const DATA_FETCH_ATTEMPTS = 3;

function wait(milliseconds) {
  return new Promise((resolve) => window.setTimeout(resolve, milliseconds));
}

async function fetchWithRetries(path) {
  let lastError = null;
  for (let attempt = 0; attempt < DATA_FETCH_ATTEMPTS; attempt += 1) {
    try {
      const response = await fetch(path, { cache: "no-store" });
      if (response.ok) return response;
      lastError = new Error(`Could not load ${path}: HTTP ${response.status}`);
      if (response.status < 500) break;
    } catch (error) {
      lastError = error;
    }
    if (attempt < DATA_FETCH_ATTEMPTS - 1) await wait(250 * (2 ** attempt));
  }
  throw lastError ?? new Error(`Could not load ${path}`);
}

async function fetchJson(path) {
  if (typeof DecompressionStream === "function") {
    try {
      const response = await fetchWithRetries(`${path}.gz`);
      if (!response.body) throw new Error(`Compressed response body was empty for ${path}`);
      const decompressed = response.body.pipeThrough(new DecompressionStream("gzip"));
      return await new Response(decompressed).json();
    } catch (error) {
      console.warn(`Compressed load failed for ${path}; retrying the original JSON`, error);
    }
  }
  return await (await fetchWithRetries(path)).json();
}

function showLoadError(error) {
  const message = error instanceof Error ? error.message : String(error);
  const loadError = document.getElementById("load-error");
  loadError.textContent = `The experiment data could not be loaded after automatic retries. ${message}`;
  loadError.hidden = false;
}

const SUS_FAMILIES = [
  ["residual_stream", "Residual stream"],
  ["residual", "Residual paths"],
  ["mlp_hidden", "MLP hidden"],
  ["attention_qkv", "Attention QKV"],
  ["weights", "Weights"],
];

const SUS_MASKS = [
  ["all_tokens", "All"],
  ["prefix_tokens", "Prefix"],
  ["target_predictors", "Target"],
  ["first_four_tokens", "First 4"],
];

const SUS_PREDICTORS = {
  same_alignment: "raw same-function alignment",
  same_minus_cross: "same-minus-cross specificity",
  same_minus_wrong_implementation: "same-minus-wrong-implementation specificity",
  same_minus_wrong_alias: "same-minus-wrong-alias specificity",
};

const PAPER_INTERFACE_FAMILIES = {
  residual_stream: {
    label: "Canonical residual stream",
    interfaces: [
      ["residual_boundary", "block boundary · ∂L/∂r"],
      ["residual_between_attention_mlp", "inside block · after attention"],
    ],
  },
  residual: {
    label: "MLP + attention residual-width paths",
    interfaces: [
      ["mlp_output", "signal into MLP output"],
      ["gate_back_to_residual", "gate path → residual"],
      ["up_back_to_residual", "up path → residual"],
      ["mlp_input_total", "combined → residual"],
      ["attention_output", "signal into attention output"],
      ["attention_context", "attention context"],
      ["query_back_to_residual", "query path → residual"],
      ["key_back_to_residual", "key path → residual"],
      ["value_back_to_residual", "value path → residual"],
      ["attention_input_total", "combined QKV → residual"],
    ],
  },
  mlp_hidden: {
    label: "MLP hidden states",
    interfaces: [
      ["mlp_hidden_product", "∂L/∂(SiLU(g) ⊙ u) · after down-proj"],
      ["gate_activation", "∂L/∂SiLU(g) · after product"],
      ["gate_preactivation", "∂L/∂g · through SiLU derivative"],
      ["up_preactivation", "∂L/∂u · after product"],
    ],
  },
  attention_qkv: {
    label: "Attention QKV states",
    interfaces: [
      ["query_preactivation", "query state"],
      ["key_preactivation", "key state"],
      ["value_preactivation", "value state"],
    ],
  },
  weights: {
    label: "Projection-weight matrices · rank-16 input sketch",
    interfaces: [
      ["weight_q_proj", "Q weight gradient"],
      ["weight_k_proj", "K weight gradient"],
      ["weight_v_proj", "V weight gradient"],
      ["weight_o_proj", "O weight gradient"],
      ["weight_gate_proj", "gate weight gradient"],
      ["weight_up_proj", "up weight gradient"],
      ["weight_down_proj", "down weight gradient"],
    ],
  },
};

const PAPER_METRICS = {
  cosine: { label: "cosine" },
  inner: { label: "Frobenius / dot" },
  projection: { label: "I/O projection" },
  dissimilarity: { label: "orthogonal dissimilarity" },
};

const PAPER_REFLECTION_FORMATS = {
  freeform: {
    label: "free-form lambda generation",
    aliasCondition: "reflection_freeform_alias_permuted",
    implementationCondition: "reflection_freeform_wrong_implementation",
  },
  code: {
    label: "multiple-choice lambda response",
    aliasCondition: "reflection_code_alias_permuted",
    implementationCondition: "reflection_code_wrong_implementation",
  },
};

const PAPER_COMPARISONS = {
  cross: { condition: null, label: "cross-function reflection" },
  alias: { condition: "alias", label: "same rule with the wrong alias" },
  impl: { condition: "implementation", label: "same alias with the wrong implementation" },
  random: { condition: "random_python_documents", label: "random Python document" },
  pretraining: {
    condition: "random_pretraining_documents",
    label: "OLMo pretraining document",
  },
};

const PAPER_SCALE_GROUPS = {
  definitions: ["cross", "alias", "impl"],
  documents: ["random", "pretraining"],
};

const PAPER_DISPLAYS = {
  gap: {
    title: "Correct I/O minus control alignment",
  },
  same: {
    title: "Actual correct-I/O ↔ rule",
  },
  control: {
    title: "Correct I/O ↔ selected control",
  },
};

const PAPER_REPORTED_BANDS = {
  all_tokens: {
    residual_stream: { start: 0, stop: 31 },
    residual: { start: 1, stop: 6 },
    mlp_hidden: { start: 0, stop: 1 },
    attention_qkv: { start: 3, stop: 4 },
    weights: { start: 1, stop: 6 },
  },
  prefix_tokens: {
    residual_stream: { start: 0, stop: 31 },
    residual: { start: 1, stop: 6 },
    mlp_hidden: { start: 0, stop: 1 },
    attention_qkv: { start: 3, stop: 4 },
    weights: { start: 1, stop: 6 },
  },
  target_predictors: {
    residual_stream: { start: 0, stop: 31 },
    residual: { start: 16, stop: 18 },
    mlp_hidden: { start: 17, stop: 18 },
    attention_qkv: { start: 16, stop: 17 },
    weights: { start: 15, stop: 19 },
  },
  first_four_tokens: {
    residual_stream: { start: 0, stop: 31 },
    residual: { start: 0, stop: 31 },
    mlp_hidden: { start: 0, stop: 31 },
    attention_qkv: { start: 0, stop: 31 },
    weights: { start: 0, stop: 31 },
  },
};

function el(name, attributes = {}, text = null) {
  const node = document.createElement(name);
  Object.entries(attributes).forEach(([key, value]) => {
    if (key === "class") node.className = value;
    else if (key.startsWith("data-")) node.setAttribute(key, value);
    else node[key] = value;
  });
  if (text !== null) node.textContent = text;
  return node;
}

function svgEl(name, attributes = {}, text = null) {
  const node = document.createElementNS(SVG_NS, name);
  Object.entries(attributes).forEach(([key, value]) => node.setAttribute(key, String(value)));
  if (text !== null) node.textContent = text;
  return node;
}

function formatFixed(value, digits = 3) {
  if (!Number.isFinite(value)) return "NaN";
  const rounded = Math.abs(value) < 0.5 * 10 ** -digits ? 0 : value;
  return rounded.toFixed(digits);
}

function formatSigned(value, digits = 3) {
  if (!Number.isFinite(value)) return "NaN";
  return `${value >= 0 ? "+" : ""}${formatFixed(value, digits)}`;
}

function exactCount(accuracy, total = 16) {
  return Math.round(accuracy * total);
}

function setPipeline(key) {
  document.querySelectorAll(".pipeline-step").forEach((button) => {
    button.classList.toggle("active", button.dataset.pipeline === key);
  });
  document.getElementById("pipeline-detail").innerHTML = PIPELINE_DETAILS[key];
}

function setMetric(key) {
  const detail = METRIC_DETAILS[key];
  document.querySelectorAll(".metric-tab").forEach((button) => {
    const active = button.dataset.metric === key;
    button.classList.toggle("active", active);
    button.setAttribute("aria-selected", String(active));
  });
  document.getElementById("metric-formula").innerHTML = detail.formula;
  document.getElementById("metric-title").textContent = detail.title;
  document.getElementById("metric-description").textContent = detail.description;
  document.getElementById("metric-note").textContent = detail.note;

  const def = document.getElementById("vector-def");
  const io = document.getElementById("vector-io");
  def.setAttribute("x2", detail.def[0]);
  def.setAttribute("y2", detail.def[1]);
  io.setAttribute("x2", detail.io[0]);
  io.setAttribute("y2", detail.io[1]);
  document.getElementById("vector-label-a").setAttribute("x", detail.def[0] - 5);
  document.getElementById("vector-label-a").setAttribute("y", detail.def[1] - 12);
  document.getElementById("vector-label-b").setAttribute("x", detail.io[0]);
  document.getElementById("vector-label-b").setAttribute("y", detail.io[1] - 12);
  const ellipse = document.getElementById("metric-ellipse");
  ellipse.style.transform = detail.ellipse;
  ellipse.style.opacity = detail.ellipseOpacity;
}

function setupStaticInteractions() {
  setPipeline("measure");
  setMetric("adam");

  document.querySelectorAll(".pipeline-step").forEach((button) => {
    button.addEventListener("click", () => setPipeline(button.dataset.pipeline));
  });
  document.querySelectorAll(".metric-tab").forEach((button) => {
    button.addEventListener("click", () => setMetric(button.dataset.metric));
  });

  document.querySelectorAll("#scatter-controls .control-button").forEach((button) => {
    button.addEventListener("click", () => {
      state.scatterPredictor = button.dataset.predictor;
      document.querySelectorAll("#scatter-controls .control-button").forEach((other) => {
        other.classList.toggle("active", other === button);
      });
      if (state.data) renderScatter();
    });
  });

  document.querySelectorAll("#heatmap-metric-controls .control-button").forEach((button) => {
    button.addEventListener("click", () => {
      state.heatMetric = button.dataset.heatmetric;
      document.querySelectorAll("#heatmap-metric-controls .control-button").forEach((other) => {
        other.classList.toggle("active", other === button);
      });
      if (state.data) renderHeatmap();
    });
  });

  const bindPaperControls = (selector, stateKey, dataKey) => {
    document.querySelectorAll(`${selector} .control-button`).forEach((button) => {
      button.addEventListener("click", () => {
        state[stateKey] = button.dataset[dataKey];
        document.querySelectorAll(`${selector} .control-button`).forEach((other) => {
          other.classList.toggle("active", other === button);
        });
        if (state.data?.activation) renderPaperActivation();
      });
    });
  };
  bindPaperControls("#paper-comparison-controls", "paperComparison", "paperComparison");
  bindPaperControls("#paper-reflection-controls", "paperReflection", "paperReflection");
  bindPaperControls("#paper-aggregation-controls", "paperAggregation", "paperAggregation");
  bindPaperControls("#paper-mask-controls", "paperMask", "paperMask");
  bindPaperControls("#paper-display-controls", "paperDisplay", "paperDisplay");
  bindPaperControls("#paper-family-controls", "paperFamily", "paperFamily");
  bindPaperControls("#paper-metric-controls", "paperMetric", "paperMetric");
  document.querySelectorAll("#paper-model-controls .model-slider-button").forEach((button) => {
    button.addEventListener("click", async () => {
      if (button.dataset.paperModel === state.paperModel) return;
      try {
        await activatePaperModel(button.dataset.paperModel);
      } catch (error) {
        console.error(error);
        showLoadError(error);
      }
    });
  });

  const bindSusceptibilityControls = (selector, stateKey, dataKey) => {
    document.querySelectorAll(`${selector} .control-button`).forEach((button) => {
      button.addEventListener("click", () => {
        state[stateKey] = button.dataset[dataKey];
        document.querySelectorAll(`${selector} .control-button`).forEach((other) => {
          other.classList.toggle("active", other === button);
        });
        if (state.data?.susceptibility) renderSusceptibility();
      });
    });
  };
  bindSusceptibilityControls("#sus-predictor-controls", "susPredictor", "susPredictor");
  bindSusceptibilityControls("#sus-reflection-controls", "susReflection", "susReflection");
  bindSusceptibilityControls("#sus-metric-controls", "susMetric", "susMetric");
  bindSusceptibilityControls("#sus-scope-controls", "susScope", "susScope");

  const bindOutlierControls = (selector, stateKey, dataKey) => {
    document.querySelectorAll(`${selector} .control-button`).forEach((button) => {
      button.addEventListener("click", () => {
        if (button.disabled) return;
        state[stateKey] = button.dataset[dataKey];
        document.querySelectorAll(`${selector} .control-button`).forEach((other) => {
          other.classList.toggle("active", other === button);
        });
        syncOutlierControlAvailability();
        if (state.data?.outliers && state.data?.activationOutliers) renderOutliers();
      });
    });
  };
  bindOutlierControls("#outlier-object-controls", "outlierObject", "outlierObject");
  bindOutlierControls("#outlier-mask-controls", "outlierMask", "outlierMask");
  bindOutlierControls("#outlier-control-controls", "outlierControl", "outlierControl");
  bindOutlierControls("#outlier-variant-controls", "outlierVariant", "outlierVariant");
  bindOutlierControls("#outlier-family-controls", "outlierFamily", "outlierFamily");
  document.querySelectorAll("#outlier-model-controls .model-slider-button").forEach((button) => {
    button.addEventListener("click", () => {
      state.outlierModel = button.dataset.outlierModel;
      document.querySelectorAll("#outlier-model-controls .model-slider-button").forEach((other) => {
        const active = other === button;
        other.classList.toggle("active", active);
        other.setAttribute("aria-checked", String(active));
      });
      if (state.data?.outliers && state.data?.activationOutliers) renderOutliers();
    });
  });

  const progressBar = document.getElementById("scroll-progress-bar");
  const updateProgress = () => {
    const available = document.documentElement.scrollHeight - window.innerHeight;
    const progress = available <= 0 ? 0 : window.scrollY / available;
    progressBar.style.width = `${Math.min(1, Math.max(0, progress)) * 100}%`;
  };
  window.addEventListener("scroll", updateProgress, { passive: true });
  updateProgress();

  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("visible");
          observer.unobserve(entry.target);
        }
      });
    },
    { threshold: 0.08 },
  );
  document.querySelectorAll(".reveal").forEach((node) => observer.observe(node));
}

async function loadData() {
  const entries = await Promise.all(
    Object.entries(DATA_PATHS).map(async ([key, path]) => {
      return [key, await fetchJson(path)];
    }),
  );
  return Object.fromEntries(entries);
}

function paperModelEntry(modelId = state.paperModel) {
  return state.data?.activationModels?.models?.find((entry) => entry.id === modelId) ?? null;
}

function syncPaperModelUrl(modelId) {
  const url = new URL(window.location.href);
  url.searchParams.set("model", modelId);
  window.history.replaceState(null, "", `${url.pathname}${url.search}${url.hash}`);
}

async function activatePaperModel(modelId, render = true) {
  const entry = paperModelEntry(modelId);
  if (!entry?.available) throw new Error(`Gradient data is unavailable for ${modelId}`);
  const slider = document.getElementById("paper-model-controls");
  slider?.classList.add("loading");
  try {
    if (!state.activationCache[modelId]) {
      const payload = await fetchJson(entry.path);
      if (payload.model_key && payload.model_key !== modelId) {
        throw new Error(`Model payload mismatch: requested ${modelId}, received ${payload.model_key}`);
      }
      state.activationCache[modelId] = payload;
    }
    state.paperModel = modelId;
    state.data.activation = state.activationCache[modelId];
    if (render) syncPaperModelUrl(modelId);
    slider.dataset.model = modelId;
    document.querySelectorAll("#paper-model-controls .model-slider-button").forEach((button) => {
      const active = button.dataset.paperModel === modelId;
      button.classList.toggle("active", active);
      button.setAttribute("aria-checked", String(active));
    });
    const note = document.getElementById("paper-model-note");
    note.textContent = {
      "olmo2-7b": "Same-model frozen gradients; the replication and susceptibility outcomes are OLMo 2.",
      "olmo3-7b": "Frozen OLMo 3 gradients on the identical batches; behavioral replication and susceptibility outcomes remain OLMo 2 only.",
      "qwen3-8b": "Frozen Qwen 3 gradients on the identical batches: the matched-minus-cross sign persists, but the target-layer and semantic-control pattern does not; behavioral outcomes remain OLMo 2 only.",
    }[modelId] ?? "Frozen cross-model gradients; behavioral outcomes remain OLMo 2 only.";
    updatePaperControlAvailability();
    verifyData();
    if (render) {
      renderPaperActivation();
      renderWeightSketchValidation();
    }
  } finally {
    slider?.classList.remove("loading");
  }
}

function functionOrder() {
  return state.data.dataset.functions.map((entry) => entry.function_id);
}

function renderOutcomes() {
  const grid = document.getElementById("outcome-grid");
  grid.replaceChildren();
  const order = functionOrder();
  const maxDisplay = 0.35;

  order.forEach((functionId) => {
    const base = state.data.base[functionId].accuracy;
    const ft = state.data.finetunes[functionId].finetuned_accuracy;
    const gain = state.data.finetunes[functionId].gen_gain;
    const card = el("article", { class: `outcome-card${gain > 0 ? " positive" : ""}` });
    card.append(el("h4", {}, FUNCTION_LABELS[functionId]));

    const labels = el("div", { class: "accuracy-labels" });
    labels.append(el("span", {}, `base ${exactCount(base)}/16`), el("span", {}, `FT ${exactCount(ft)}/16`));
    card.append(labels);

    const track = el("div", { class: "accuracy-track" });
    const baseBar = el("i", { class: "accuracy-bar base" });
    const ftBar = el("i", { class: "accuracy-bar ft" });
    baseBar.style.height = `${Math.max(2, (base / maxDisplay) * 100)}%`;
    ftBar.style.height = `${Math.max(2, (ft / maxDisplay) * 100)}%`;
    track.append(baseBar, ftBar);
    card.append(track);
    card.append(el("span", { class: "gain-pill" }, gain > 0 ? `gain +${exactCount(gain)}/16` : "gain 0/16"));
    grid.append(card);
  });
}

function getPredictorData() {
  const order = functionOrder();
  const sameRows = Object.fromEntries(
    state.data.similarity.global_matching
      .filter((row) => row.same_function)
      .map((row) => [row.definition_function, row]),
  );
  const activations = Object.fromEntries(
    state.data.similarity.activation_global.map((row) => [row.function_id, row.global_cosine]),
  );
  const values = {
    adam: Object.fromEntries(order.map((id) => [id, sameRows[id].adam_cosine])),
    plain: Object.fromEntries(order.map((id) => [id, sameRows[id].plain_cosine])),
    activation: activations,
  };
  const rhos = {
    adam: state.data.summary.rho_global_adam,
    plain: state.data.summary.rho_global_plain,
    activation: state.data.summary.rho_activation,
  };
  const labels = {
    adam: "global Adam-gradient cosine",
    plain: "global plain-gradient cosine",
    activation: "global residual activation cosine",
  };
  const interpretations = {
    adam: "Weakly positive, but gains occupy only two tied levels. A hint—not a proof of predictive geometry.",
    plain: "Exactly zero rank association in this tiny sample. Raw Euclidean geometry adds no ordering signal.",
    activation: "The simpler representation-similarity baseline ranks gains in the wrong direction here.",
  };
  return { values, rhos, labels, interpretations };
}

function renderScatter() {
  const svg = document.getElementById("scatter-chart");
  svg.replaceChildren();
  const order = functionOrder();
  const predictor = getPredictorData();
  const key = state.scatterPredictor;
  const points = order.map((id) => ({
    id,
    x: predictor.values[key][id],
    y: state.data.finetunes[id].gen_gain,
  }));

  const width = 760;
  const height = 410;
  const margin = { left: 72, right: 25, top: 35, bottom: 62 };
  const innerWidth = width - margin.left - margin.right;
  const innerHeight = height - margin.top - margin.bottom;
  let xMin = Math.min(...points.map((point) => point.x));
  let xMax = Math.max(...points.map((point) => point.x));
  const xSpan = Math.max(1e-9, xMax - xMin);
  xMin -= xSpan * 0.12;
  xMax += xSpan * 0.12;
  const yMin = -0.012;
  const yMax = 0.078;
  const xScale = (value) => margin.left + ((value - xMin) / (xMax - xMin)) * innerWidth;
  const yScale = (value) => margin.top + ((yMax - value) / (yMax - yMin)) * innerHeight;

  const yTicks = [0, 0.02, 0.04, 0.06];
  yTicks.forEach((value) => {
    const y = yScale(value);
    svg.append(svgEl("line", { x1: margin.left, y1: y, x2: width - margin.right, y2: y, class: "chart-grid" }));
    svg.append(svgEl("text", { x: margin.left - 12, y: y + 4, "text-anchor": "end", class: "chart-tick" }, value.toFixed(2)));
  });

  const xTicks = Array.from({ length: 5 }, (_, index) => xMin + ((xMax - xMin) * index) / 4);
  xTicks.forEach((value) => {
    const x = xScale(value);
    svg.append(svgEl("line", { x1: x, y1: margin.top, x2: x, y2: height - margin.bottom, class: "chart-grid" }));
    const digits = key === "activation" ? 3 : Math.abs(xSpan) < 0.01 ? 4 : 3;
    svg.append(svgEl("text", { x, y: height - margin.bottom + 22, "text-anchor": "middle", class: "chart-tick" }, formatFixed(value, digits)));
  });

  svg.append(svgEl("line", { x1: margin.left, y1: height - margin.bottom, x2: width - margin.right, y2: height - margin.bottom, class: "chart-axis" }));
  svg.append(svgEl("line", { x1: margin.left, y1: margin.top, x2: margin.left, y2: height - margin.bottom, class: "chart-axis" }));
  svg.append(svgEl("text", { x: margin.left + innerWidth / 2, y: height - 13, "text-anchor": "middle", class: "chart-label" }, predictor.labels[key]));
  const yLabel = svgEl("text", { x: 17, y: margin.top + innerHeight / 2, "text-anchor": "middle", class: "chart-label", transform: `rotate(-90 17 ${margin.top + innerHeight / 2})` }, "generalization gain");
  svg.append(yLabel);

  const labelOffsets = [
    [-8, -15], [8, 25], [-8, 36], [8, 22], [-8, -17], [8, 37], [-8, -28],
  ];
  points.forEach((point, index) => {
    const x = xScale(point.x);
    const y = yScale(point.y);
    const positive = point.y > 0;
    const circle = svgEl("circle", {
      cx: x,
      cy: y,
      r: 6,
      fill: positive ? "#ef6f51" : "#4f86de",
      class: "scatter-point",
      tabindex: "0",
    });
    const tip = `<b>${FUNCTION_LABELS[point.id]}</b><br>${predictor.labels[key]}: ${formatFixed(point.x, 4)}<br>gain: ${exactCount(point.y)}/16 (${formatFixed(point.y, 4)})`;
    bindTooltip(circle, tip);
    svg.append(circle);

    const [dx, dy] = labelOffsets[index];
    const anchor = dx < 0 ? "end" : "start";
    svg.append(svgEl("text", { x: x + dx, y: y + dy, "text-anchor": anchor, class: "point-label" }, FUNCTION_SHORT[point.id]));
  });

  document.getElementById("scatter-rho").textContent = formatFixed(predictor.rhos[key], 3);
  document.getElementById("scatter-interpretation").textContent = predictor.interpretations[key];
}

function buildFunctionControls() {
  const container = document.getElementById("function-controls");
  container.replaceChildren();
  const options = [{ id: "average", label: "Average" }, ...functionOrder().map((id) => ({ id, label: FUNCTION_SHORT[id] }))];
  options.forEach((option) => {
    const button = el("button", { class: `control-button${option.id === "average" ? " active" : ""}`, type: "button" }, option.label);
    button.dataset.function = option.id;
    button.addEventListener("click", () => {
      state.heatFunction = option.id;
      container.querySelectorAll("button").forEach((other) => other.classList.toggle("active", other === button));
      renderHeatmap();
    });
    container.append(button);
  });
}

function heatRows() {
  const rows = state.data.similarity.group_metrics;
  if (state.heatFunction !== "average") {
    return rows.filter((row) => row.function_id === state.heatFunction);
  }

  const grouped = new Map();
  rows.forEach((row) => {
    const key = `${row.layer}:${row.module}`;
    if (!grouped.has(key)) grouped.set(key, []);
    grouped.get(key).push(row);
  });
  return [...grouped.values()].map((cellRows) => ({
    function_id: "average",
    layer: cellRows[0].layer,
    module: cellRows[0].module,
    parameter_count: cellRows[0].parameter_count,
    adam_cosine: cellRows.reduce((sum, row) => sum + row.adam_cosine, 0) / cellRows.length,
    adam_dimension_matched_cosine:
      cellRows.reduce((sum, row) => sum + row.adam_dimension_matched_cosine, 0) / cellRows.length,
    adam_definition_norm: cellRows.reduce((sum, row) => sum + row.adam_definition_norm, 0) / cellRows.length,
    adam_io_norm: cellRows.reduce((sum, row) => sum + row.adam_io_norm, 0) / cellRows.length,
  }));
}

function colorMix(a, b, amount) {
  const value = a.map((channel, index) => Math.round(channel + (b[index] - channel) * amount));
  return `rgb(${value.join(",")})`;
}

function heatColor(value, limit) {
  const neutral = [236, 229, 214];
  const negative = [65, 105, 180];
  const positive = [227, 106, 73];
  const normalized = Math.max(-1, Math.min(1, limit === 0 ? 0 : value / limit));
  return normalized < 0
    ? colorMix(neutral, negative, Math.abs(normalized))
    : colorMix(neutral, positive, normalized);
}

function paperVectorKey(layer, interfaceName) {
  return `layer_${String(layer).padStart(2, "0")}__${interfaceName}__${state.paperMask}`;
}

function paperLayerCount() {
  return state.data.activation?.model_manifest?.layer_count ?? 32;
}

function paperReportedBand() {
  const layerCount = paperLayerCount();
  const reference = PAPER_REPORTED_BANDS[state.paperMask][state.paperFamily];
  if (state.paperFamily === "residual_stream" || state.paperMask === "first_four_tokens") {
    return { start: 0, stop: layerCount - 1 };
  }
  return {
    start: Math.min(reference.start, layerCount - 1),
    stop: Math.min(reference.stop, layerCount - 1),
  };
}

function paperCellValue(
  layer,
  interfaceName,
  comparisonKey = state.paperComparison,
  activation = state.data.activation,
) {
  const summary = activation.vectors[paperVectorKey(layer, interfaceName)];
  const comparison = PAPER_COMPARISONS[comparisonKey];
  const reflection = PAPER_REFLECTION_FORMATS[state.paperReflection];
  if (!summary) {
    return {
      gap: Number.NaN,
      same: Number.NaN,
      control: Number.NaN,
      label: comparison.label,
      ruleLabel: reflection.label,
      pValue: Number.NaN,
      batchStd: Number.NaN,
      positionStats: null,
      missing: true,
    };
  }
  const reflectionSummary = state.paperReflection === "code" ? summary.code_reflection : summary;
  const metricSummary = {
    cosine: reflectionSummary,
    inner: reflectionSummary.frobenius_inner_product,
    projection: reflectionSummary.io_projection,
    dissimilarity: reflectionSummary.orthogonal_dissimilarity,
  }[state.paperMetric];
  if (!metricSummary) {
    return {
      gap: Number.NaN,
      same: Number.NaN,
      control: Number.NaN,
      label: comparison.label,
      ruleLabel: reflection.label,
      pValue: Number.NaN,
      batchStd: Number.NaN,
      positionStats: null,
      missing: true,
    };
  }
  const view = state.paperAggregation === "pooled"
    ? metricSummary.pooled_256_example
    : metricSummary;
  const same = view.same_function.mean;
  const reflectionConditions = {
    alias: reflection.aliasCondition,
    implementation: reflection.implementationCondition,
  };
  const condition = reflectionConditions[comparison.condition] ?? comparison.condition;
  const control = condition === null ? view.cross_function.mean : view.controls[condition].mean;
  const rawPositionStatistics = summary.gradient_position_statistics;
  const positionView = state.paperAggregation === "pooled"
    ? rawPositionStatistics?.pooled_256_example
    : rawPositionStatistics?.batch_64;
  const ioPositionStatistics = positionView?.regression_correct;
  const positionStats = ioPositionStatistics
    ? Object.fromEntries(
      Object.entries(ioPositionStatistics).map(([name, statistic]) => [name, statistic.mean]),
    )
    : null;
  return {
    gap: same - control,
    same,
    control,
    label: comparison.label,
    ruleLabel: reflection.label,
    pValue: state.paperMetric === "cosine" ? reflectionSummary.permutation_p_value : Number.NaN,
    batchStd: metricSummary.same_function.sample_std,
    positionStats,
  };
}

function meanCellValue(cells, key) {
  return cells.reduce((sum, cell) => sum + cell[key], 0) / cells.length;
}

function meanPositionStatistic(cells, key) {
  const values = cells
    .map((cell) => cell.positionStats?.[key])
    .filter(Number.isFinite);
  return values.length === 0
    ? Number.NaN
    : values.reduce((sum, value) => sum + value, 0) / values.length;
}

function paperPositionLabel(value) {
  return Number.isFinite(value) ? paperValueLabel(value) : "n/a";
}

function paperValueLabel(value, digits = 4) {
  if (!Number.isFinite(value)) return "NaN";
  const absolute = Math.abs(value);
  if (state.paperMetric !== "cosine" && absolute !== 0 && (absolute >= 1e4 || absolute < 1e-3)) {
    return `${value >= 0 ? "+" : ""}${value.toExponential(2)}`;
  }
  return formatSigned(value, digits);
}

function paperScaleGroup() {
  return PAPER_SCALE_GROUPS.definitions.includes(state.paperComparison)
    ? "definitions"
    : "documents";
}

function paperColorFields() {
  return state.paperDisplay === "gap" ? ["gap"] : ["same", "control"];
}

function paperInterfaceRows(familyKey = state.paperFamily) {
  const family = PAPER_INTERFACE_FAMILIES[familyKey];
  const layerCount = paperLayerCount();
  if (familyKey === "residual_stream") {
    const boundaryPoints = [
      {
        column: 0,
        layer: 0,
        sourceLayer: 0,
        sourceInterface: "residual_before_attention",
        pointLabel: "embedding output → block 0 input",
      },
      ...Array.from({ length: layerCount }, (_, layer) => ({
        column: layer + 1,
        layer,
        sourceLayer: layer,
        sourceInterface: "residual_after_mlp",
        pointLabel: layer < layerCount - 1
          ? `block ${layer} output → block ${layer + 1} input`
          : `block ${layerCount - 1} output → final normalization`,
      })),
    ];
    return [
      {
        key: "residual_boundary",
        label: family.interfaces[0][1],
        points: boundaryPoints,
      },
      {
        key: "residual_between_attention_mlp",
        label: family.interfaces[1][1],
        points: Array.from({ length: layerCount }, (_, layer) => ({
          column: layer + 1,
          layer,
          sourceLayer: layer,
          sourceInterface: "residual_between_attention_mlp",
          pointLabel: `block ${layer}, between attention and MLP`,
        })),
      },
    ];
  }
  return family.interfaces.map(([interfaceName, interfaceLabel]) => ({
    key: interfaceName,
    label: interfaceLabel,
    points: Array.from({ length: layerCount }, (_, layer) => ({
      column: layer,
      layer,
      sourceLayer: layer,
      sourceInterface: interfaceName,
      pointLabel: `layer ${layer}`,
    })),
  }));
}

function paperColumnCount() {
  return state.paperFamily === "residual_stream" ? paperLayerCount() + 1 : paperLayerCount();
}

function niceColorLimit(quantile, stepsPerPower = 2) {
  const exponent = 10 ** Math.floor(Math.log10(quantile));
  return Math.ceil((quantile / exponent) * stepsPerPower) * exponent / stepsPerPower;
}

function paperColorLimit(rows) {
  // Raw Same/Control values retain a shared scale within their definition- or
  // document-control group so their magnitudes remain directly comparable.
  // A Difference map is a within-comparison contrast: scale it from only the
  // selected comparison, otherwise a large contrast in a neighboring control
  // can erase the selected map's layer pattern.
  const comparisonKeys = state.paperDisplay === "gap"
    ? [state.paperComparison]
    : PAPER_SCALE_GROUPS[paperScaleGroup()];
  const colorFields = paperColorFields();
  const comparisonCells = comparisonKeys.flatMap((comparisonKey) =>
    rows.flatMap((row) =>
      row.points.map((point) => paperCellValue(
        point.sourceLayer,
        point.sourceInterface,
        comparisonKey,
        state.data.activation,
      )),
    ),
  );
  const values = comparisonCells
    .flatMap((cell) => colorFields.map((field) => cell[field]))
    .filter(Number.isFinite)
    .map(Math.abs)
    .sort((left, right) => left - right);
  if (values.length === 0 || values[values.length - 1] === 0) return 1;
  const scaleStatistic = values[
    Math.min(values.length - 1, Math.floor(values.length * 0.98))
  ];
  return niceColorLimit(scaleStatistic, 20);
}

function verifySameFieldInvariant(rows) {
  rows.forEach((row) => {
    row.points.forEach((point) => {
      const values = Object.keys(PAPER_COMPARISONS).map((comparisonKey) =>
        paperCellValue(point.sourceLayer, point.sourceInterface, comparisonKey).same,
      );
      if (!values.every((value) => Object.is(value, values[0]))) {
        throw new Error(
          `Same field changed with Comparison at ${point.pointLabel}, ${row.key}`,
        );
      }
    });
  });
}

function verifyResidualBoundaryInvariant() {
  for (let layer = 0; layer < paperLayerCount() - 1; layer += 1) {
    Object.keys(PAPER_COMPARISONS).forEach((comparisonKey) => {
      const afterMlp = paperCellValue(layer, "residual_after_mlp", comparisonKey);
      const beforeAttention = paperCellValue(
        layer + 1,
        "residual_before_attention",
        comparisonKey,
      );
      const scalarFieldsMatch = ["same", "control", "gap"].every((field) =>
        Object.is(afterMlp[field], beforeAttention[field]),
      );
      const positionFieldsMatch = JSON.stringify(afterMlp.positionStats)
        === JSON.stringify(beforeAttention.positionStats);
      if (!scalarFieldsMatch || !positionFieldsMatch) {
        throw new Error(
          `Residual boundary mismatch between block ${layer} output and block ${layer + 1} input`,
        );
      }
    });
  }
}

function renderPaperActivation() {
  const container = document.getElementById("paper-gradient-heatmap");
  container.replaceChildren();
  const family = PAPER_INTERFACE_FAMILIES[state.paperFamily];
  const rows = paperInterfaceRows();
  const columnCount = paperColumnCount();
  container.style.setProperty("--paper-column-count", String(columnCount));
  verifySameFieldInvariant(rows);
  if (state.paperFamily === "residual_stream") verifyResidualBoundaryInvariant();
  const cells = rows.flatMap((row) =>
    row.points.map((point) => ({
      ...point,
      rowKey: row.key,
      ...paperCellValue(point.sourceLayer, point.sourceInterface),
    })),
  );
  const displayKey = state.paperDisplay === "gap" ? "gap" : state.paperDisplay;
  cells.forEach((cell) => {
    cell.display = cell[displayKey];
  });
  const display = PAPER_DISPLAYS[state.paperDisplay];
  const reflection = PAPER_REFLECTION_FORMATS[state.paperReflection];
  const metric = PAPER_METRICS[state.paperMetric];
  const model = paperModelEntry();
  const colorLimit = paperColorLimit(rows);
  const legendDigits = 3;
  document.getElementById("paper-map-title").textContent =
    `${model?.label ?? state.paperModel} · ${display.title} ${metric.label} · ${reflection.label} · ${family.label}`;
  document.getElementById("paper-legend-low").textContent = paperValueLabel(
    -colorLimit,
    legendDigits,
  );
  document.getElementById("paper-legend-center").textContent = "0.00";
  document.getElementById("paper-legend-high").textContent = paperValueLabel(
    colorLimit,
    legendDigits,
  );
  const scaleGroup = paperScaleGroup();
  if (state.paperDisplay === "gap") {
    document.getElementById("paper-legend-copy").textContent =
      `selected-comparison Difference-only scale for ${PAPER_COMPARISONS[state.paperComparison].label} · outer 2% clip; compare layer patterns, not colors across Comparison selections`;
  } else {
    document.getElementById("paper-legend-copy").textContent = scaleGroup === "definitions"
      ? "current-model definition-control shared Same + Control scale across Cross function, Wrong alias, and Wrong impl · outer 2% clip"
      : "current-model document-control shared Same + Control scale across Random Python and OLMo pretraining · outer 2% clip";
  }

  const headerLabel = state.paperFamily === "residual_stream" ? "boundary →" : "layer →";
  container.append(el("span", { class: "paper-layer-label" }, headerLabel));
  for (let column = 0; column < columnCount; column += 1) {
    const layer = state.paperFamily === "residual_stream" ? column - 1 : column;
    const label = state.paperFamily === "residual_stream" && column === 0
      ? "emb"
      : layer % 4 === 0 ? String(layer) : "·";
    container.append(el("span", { class: "paper-layer-label" }, label));
  }
  rows.forEach((row) => {
    container.append(el("span", { class: "paper-interface-label" }, row.label));
    for (let column = 0; column < columnCount; column += 1) {
      const cellData = cells.find(
        (cell) => cell.column === column && cell.rowKey === row.key,
      );
      if (!cellData) {
        container.append(el("div", { class: "paper-gradient-cell structural-empty" }));
        continue;
      }
      const cell = el("div", { class: "paper-gradient-cell", tabIndex: 0 });
      if (cellData.missing) {
        cell.classList.add("missing");
        cell.setAttribute(
          "aria-label",
          `${cellData.pointLabel}, ${row.label}, omitted because the selected-mask gradient is exactly zero`,
        );
        bindTooltip(
          cell,
          `<b>${cellData.pointLabel} · ${row.label}</b><br>the selected position-mask gradient is exactly zero here, so this cell is omitted from the shared comparison set`,
        );
        container.append(cell);
        continue;
      }
      cell.style.background = heatColor(cellData.display, colorLimit);
      cell.setAttribute(
        "aria-label",
        `${cellData.pointLabel}, ${row.label}, ${display.title} ${metric.label} ${paperValueLabel(cellData.display)}`,
      );
      const batchNote = state.paperAggregation === "batches"
        ? `<br>across-batch same-function SD: ${formatFixed(cellData.batchStd, 4)}`
        : "<br>exact target-token-weighted 256-example gradient";
      const permutationNote = state.paperComparison === "cross" && state.paperMetric === "cosine"
        ? `<br>diagonal permutation p: ${formatFixed(cellData.pValue, 3)}`
        : "";
      const positionNote = cellData.positionStats
        ? `<br><br><b>Correct-I/O token aggregation</b><br>summed-gradient norm: ${paperValueLabel(cellData.positionStats.summed_vector_norm)}<br>position RSS norm: ${paperValueLabel(cellData.positionStats.root_sum_squared_position_norms)}<br>per-position RMS norm: ${paperValueLabel(cellData.positionStats.per_position_rms_gradient_norm)}<br>token-sum coherence: ${formatFixed(cellData.positionStats.token_sum_coherence, 3)}`
        : "<br><br>Per-position energy is unavailable for matrix-gradient sketches.";
      bindTooltip(
        cell,
        `<b>${cellData.pointLabel} · ${row.label}</b><br>${metric.label} · correct I/O ↔ ${cellData.ruleLabel}: ${paperValueLabel(cellData.same)}<br>control (${cellData.label}): ${paperValueLabel(cellData.control)}<br>difference: ${paperValueLabel(cellData.gap)}${batchNote}${permutationNote}${positionNote}`,
      );
      container.append(cell);
    }
  });

  const band = paperReportedBand();
  const bandCells = cells.filter((cell) => cell.layer >= band.start && cell.layer <= band.stop);
  const same = meanCellValue(bandCells, "same");
  const control = meanCellValue(bandCells, "control");
  const gap = meanCellValue(bandCells, "gap");
  const favorable = state.paperMetric === "dissimilarity"
    ? bandCells.filter((cell) => cell.gap < 0).length
    : bandCells.filter((cell) => cell.gap > 0).length;
  const favorableDirection = state.paperMetric === "dissimilarity"
    ? "negative (the matched rule is less dissimilar)"
    : "positive";
  const aggregationLabel = state.paperAggregation === "pooled"
    ? "exact pooled-256 view"
    : "mean of four independent batch-64 values";
  const maskLabel = {
    target_predictors: "target-predicting positions",
    prefix_tokens: "non-target-predicting positions",
    all_tokens: "all non-padding positions",
    first_four_tokens: "the first four non-padding positions per sequence",
  }[state.paperMask];
  const selectionFreeBand = band.start === 0 && band.stop === paperLayerCount() - 1;
  document.getElementById("paper-pattern-tag").textContent = selectionFreeBand
    ? "All-layer positional diagnostic"
    : state.paperMask === "target_predictors"
      ? "Mid-layer function-conditioned band"
      : "Early control-resilient band";
  document.getElementById("paper-pattern-title").textContent = state.paperFamily === "residual_stream"
    ? `Embedding boundary + blocks 0–${paperLayerCount() - 1}`
    : `Layers ${band.start}–${band.stop}`;
  const crossModelBandNote = state.paperModel !== "olmo2-7b" && !selectionFreeBand
    ? ` The layer interval is the fixed OLMo 2 reference band, transferred unchanged rather than selected on ${paperModelEntry()?.label ?? state.paperModel}.`
    : "";
  const bandDescription = state.paperFamily === "residual_stream"
    ? `Values average ${bandCells.length} unique embedding-boundary, block-boundary, and inside-block cells in the ${aggregationLabel}, using ${maskLabel}.${crossModelBandNote}`
    : `Values average layers ${band.start}–${band.stop} × ${rows.length} interfaces in the ${aggregationLabel}, using ${maskLabel}.${crossModelBandNote}`;
  if (state.paperDisplay === "same") {
    document.getElementById("paper-pattern-copy").textContent =
      `This field is correct I/O versus its correct same-function ${reflection.label}. The Comparison selection does not enter any heatmap cell. ${bandDescription}`;
  } else if (state.paperDisplay === "control") {
    document.getElementById("paper-pattern-copy").textContent =
      `This field is correct I/O versus ${PAPER_COMPARISONS[state.paperComparison].label}; only this right-hand source changes with Comparison. ${bandDescription}`;
  } else {
    document.getElementById("paper-pattern-copy").textContent =
      `${favorable}/${bandCells.length} interface-layer differences are ${favorableDirection} against ${PAPER_COMPARISONS[state.paperComparison].label}. ${bandDescription}`;
  }
  document.getElementById("paper-same-label").textContent = `actual same ${metric.label}`;
  document.getElementById("paper-control-label").textContent = `actual control ${metric.label}`;
  document.getElementById("paper-gap-label").textContent = `${metric.label} difference`;
  document.getElementById("paper-same-value").textContent = paperValueLabel(same);
  document.getElementById("paper-control-value").textContent = paperValueLabel(control);
  document.getElementById("paper-gap-value").textContent = paperValueLabel(gap);
  document.getElementById("paper-summed-norm").textContent = paperPositionLabel(
    meanPositionStatistic(bandCells, "summed_vector_norm"),
  );
  document.getElementById("paper-position-rss").textContent = paperPositionLabel(
    meanPositionStatistic(bandCells, "root_sum_squared_position_norms"),
  );
  document.getElementById("paper-position-rms").textContent = paperPositionLabel(
    meanPositionStatistic(bandCells, "per_position_rms_gradient_norm"),
  );
  const coherence = meanPositionStatistic(bandCells, "token_sum_coherence");
  document.getElementById("paper-sum-coherence").textContent = Number.isFinite(coherence)
    ? formatFixed(coherence, 3)
    : "n/a";
  document.querySelectorAll("[data-paper-readout]").forEach((readout) => {
    readout.classList.toggle("active", readout.dataset.paperReadout === state.paperDisplay);
  });

}

function renderWeightSketchValidation() {
  const validation = state.data.activation?.weight_sketch_validation?.overall;
  if (!validation) return;
  const asymmetricValidationAvailable = Number.isFinite(validation.io_projection_spearman)
    && Number.isFinite(validation.orthogonal_dissimilarity_spearman);
  document.getElementById("weight-sketch-copy").textContent = asymmetricValidationAvailable
    ? `Each matrix keeps every output row and a fixed rank-16 Rademacher projection of its input axis. Against ${validation.cells.toLocaleString()} archived exact 1B matrix pairs, Spearman agreement is ${formatFixed(validation.cosine_spearman, 3)} for cosine, ${formatFixed(validation.io_projection_spearman, 3)} for signed projection, and ${formatFixed(validation.orthogonal_dissimilarity_spearman, 3)} for relative orthogonal magnitude. This validates the approximation—not the current 7B scientific result.`
    : `Each matrix keeps every output row and a fixed rank-16 Rademacher projection of its input axis. Against ${validation.cells.toLocaleString()} archived exact 1B matrix pairs, cosine patterns reach Spearman ${formatFixed(validation.cosine_spearman, 3)}. The asymmetric-metric validation is still being exported.`;
}

function susceptibilityRows() {
  return state.data.susceptibility.all_rows.filter((row) =>
    row.reflection === state.susReflection
      && row.metric === state.susMetric
      && row.predictor === state.susPredictor
      && row.scope === state.susScope,
  );
}

function renderSusceptibilityBottomline() {
  const rows = state.data.susceptibility.all_rows.filter((row) =>
    row.metric === state.susMetric && row.predictor === state.susPredictor,
  );
  if (rows.length === 0) {
    throw new Error("Susceptibility analysis has no rows for this selection");
  }
  const metricLabels = {
    cosine: "cosine",
    frobenius_inner_product: "Frobenius / dot",
    io_projection: "I/O projection",
    orthogonal_dissimilarity: "orthogonal dissimilarity",
  };
  const expectedSign = state.susMetric === "orthogonal_dissimilarity" ? -1 : 1;
  const rho = (row) => row.outcomes.mean_choice_probability_gain.rank_aggregate_spearman;
  const directional = rows.filter((row) => rho(row) * expectedSign > 0).length;
  const meanRho = rows.reduce((sum, row) => sum + rho(row), 0) / rows.length;
  const correctedRows = rows.filter((row) => Number.isFinite(row.bh_q_value));
  const significant = correctedRows.filter(
    (row) => row.bh_q_value < 0.05 && rho(row) * expectedSign > 0,
  ).length;
  const allLayer = rows.filter((row) => row.scope === "all_layers");
  const reflectionSummary = ["freeform", "code"].map((reflection) => {
    const subset = allLayer.filter((row) => row.reflection === reflection);
    const count = subset.filter((row) => rho(row) * expectedSign > 0).length;
    const mean = subset.reduce((sum, row) => sum + rho(row), 0) / subset.length;
    const label = reflection === "freeform" ? "free-form lambda" : "lambda-choice";
    return `${label} ${count}/${subset.length} (mean ρ ${formatSigned(mean, 3)})`;
  });
  const directionLabel = expectedSign > 0 ? "positive as predicted" : "negative as predicted";
  const predictorLabel = state.susMetric === "orthogonal_dissimilarity"
    ? SUS_PREDICTORS[state.susPredictor].replace("alignment", "dissimilarity")
    : SUS_PREDICTORS[state.susPredictor];
  document.getElementById("sus-overall-label").textContent =
    `${metricLabels[state.susMetric]} · ${predictorLabel}`;
  document.getElementById("sus-overall-direction").textContent = `${directional} / ${rows.length}`;
  document.getElementById("sus-overall-direction-label").textContent = directionLabel;
  document.getElementById("sus-overall-mean").textContent = formatSigned(meanRho, 3);
  document.getElementById("sus-overall-mean-label").textContent = `across ${rows.length} views`;
  document.getElementById("sus-overall-q").textContent = correctedRows.length
    ? `${significant} / ${correctedRows.length}`
    : "exploratory";
  document.getElementById("sus-overall-q-label").textContent = correctedRows.length
    ? "expected sign and q < .05"
    : "no configured BH family";
  document.getElementById("sus-overall-copy").textContent =
    `Selection-free all-layer split: ${reflectionSummary.join("; ")}. `
    + "These are descriptive function-level associations, not causal evidence.";
}

function renderMatchedConsensus() {
  const rows = state.data.susceptibility.format_matched_consensus_rows?.filter(
    (row) => row.metric === state.susMetric,
  ) ?? [];
  if (rows.length !== 2) {
    throw new Error(`Expected two format-matched consensus rows, found ${rows.length}`);
  }
  const metricLabels = {
    cosine: "Cosine",
    frobenius_inner_product: "Frobenius / dot",
    io_projection: "I/O projection",
    orthogonal_dissimilarity: "Orthogonal dissimilarity",
  };
  document.getElementById("matched-consensus-title").textContent =
    `${metricLabels[state.susMetric]} · format-matched all-layer consensus`;
  [["freeform", "matched-freeform"], ["code", "matched-code"]].forEach(
    ([reflection, idPrefix]) => {
      const row = rows.find((candidate) => candidate.reflection === reflection);
      document.getElementById(`${idPrefix}-rho`).textContent = `ρ ${formatSigned(row.spearman, 3)}`;
      document.getElementById(`${idPrefix}-stats`).textContent =
        `p ${formatFixed(row.permutation_p_value, 4)} · q₈ ${formatFixed(row.bh_q_value, 4)} · 95% [${formatSigned(row.bootstrap_95[0], 2)}, ${formatSigned(row.bootstrap_95[1], 2)}]`;
    },
  );
}

function renderSusceptibilityScatter(row) {
  const svg = document.getElementById("sus-scatter");
  svg.replaceChildren();
  const outcomes = state.data.susceptibility.per_function_outcomes;
  const predictor = row.rank_aggregate_by_function;
  const functionIds = state.data.susceptibility.function_order;
  const points = functionIds.map((functionId) => ({
    functionId,
    x: predictor[functionId],
    y: outcomes[functionId].mean_choice_probability_gain,
  }));
  const xValues = points.map((point) => point.x);
  const yValues = points.map((point) => point.y);
  const xMin = Math.min(...xValues);
  const xMax = Math.max(...xValues);
  const yMin = Math.min(0, ...yValues);
  const yMax = Math.max(...yValues);
  const left = 42;
  const right = 416;
  const top = 13;
  const bottom = 220;
  const xScale = (value) => left + ((value - xMin) / Math.max(1e-12, xMax - xMin)) * (right - left);
  const yScale = (value) => bottom - ((value - yMin) / Math.max(1e-12, yMax - yMin)) * (bottom - top);
  svg.append(
    svgEl("line", { x1: left, y1: bottom, x2: right, y2: bottom, class: "sus-axis" }),
    svgEl("line", { x1: left, y1: top, x2: left, y2: bottom, class: "sus-axis" }),
    svgEl("line", {
      x1: left,
      y1: yScale(0),
      x2: right,
      y2: yScale(0),
      class: "sus-axis",
      "stroke-dasharray": "3 4",
    }),
    svgEl("text", { x: left, y: 246, class: "svg-small" }, "lower predictor rank"),
    svgEl("text", { x: right, y: 246, class: "svg-small", "text-anchor": "end" }, "higher predictor rank"),
  );
  points.forEach((point) => {
    const dot = svgEl("circle", {
      cx: xScale(point.x),
      cy: yScale(point.y),
      r: 5,
      class: "sus-dot",
      tabIndex: 0,
    });
    bindTooltip(
      dot,
      `<b>${point.functionId}</b><br>predictor percentile: ${formatFixed(point.x, 3)}<br>mean choice-probability gain: ${formatSigned(point.y, 3)}`,
    );
    svg.append(dot);
  });
}

function renderSusceptibility() {
  const rows = susceptibilityRows();
  const availableFamilies = new Set(rows.map((row) => row.family));
  const availableMasks = new Set(rows.map((row) => row.mask));
  const activeFamilies = SUS_FAMILIES.filter(([family]) => availableFamilies.has(family));
  const activeMasks = SUS_MASKS.filter(([mask]) => availableMasks.has(mask));
  if (rows.length !== activeFamilies.length * activeMasks.length) {
    throw new Error(
      `Expected ${activeFamilies.length * activeMasks.length} susceptibility cells, found ${rows.length}`,
    );
  }
  const rowByKey = new Map(rows.map((row) => [`${row.family}:${row.mask}`, row]));
  const selectedKey = `${state.susFamily}:${state.susMask}`;
  const selected = rowByKey.get(selectedKey) ?? rows[0];
  state.susFamily = selected.family;
  state.susMask = selected.mask;
  renderSusceptibilityBottomline();
  renderMatchedConsensus();

  const grid = document.getElementById("sus-correlation-grid");
  grid.replaceChildren();
  grid.style.gridTemplateColumns = `minmax(130px, 1.25fr) repeat(${activeMasks.length}, minmax(72px, 1fr))`;
  grid.append(el("div", { class: "sus-grid-label column" }, "family ↓"));
  activeMasks.forEach(([, label]) => {
    grid.append(el("div", { class: "sus-grid-label column" }, label));
  });
  activeFamilies.forEach(([family, label]) => {
    grid.append(el("div", { class: "sus-grid-label" }, label));
    activeMasks.forEach(([mask]) => {
      const row = rowByKey.get(`${family}:${mask}`);
      const metrics = row.outcomes.mean_choice_probability_gain;
      const rho = metrics.rank_aggregate_spearman;
      const cell = el("button", { class: "sus-grid-cell", type: "button" }, formatSigned(rho, 2));
      cell.style.background = heatColor(rho, 1);
      cell.style.color = Math.abs(rho) > 0.48 ? "#fffdf8" : "#0a1214";
      cell.classList.toggle("active", family === state.susFamily && mask === state.susMask);
      cell.setAttribute("aria-label", `${label}, ${mask}, Spearman rho ${formatSigned(rho, 3)}`);
      cell.addEventListener("click", () => {
        state.susFamily = family;
        state.susMask = mask;
        renderSusceptibility();
      });
      bindTooltip(
        cell,
        `<b>${label} · ${mask.replaceAll("_", " ")}</b><br>Spearman ρ: ${formatSigned(rho, 3)}<br>permutation p: ${formatFixed(row.permutation_p_value, 4)}<br>95% bootstrap: [${formatSigned(row.bootstrap_95[0], 2)}, ${formatSigned(row.bootstrap_95[1], 2)}]`,
      );
      grid.append(cell);
    });
  });

  const familyLabel = activeFamilies.find(([key]) => key === selected.family)[1];
  const maskLabel = activeMasks.find(([key]) => key === selected.mask)[1];
  const metrics = selected.outcomes.mean_choice_probability_gain;
  const rho = metrics.rank_aggregate_spearman;
  const qValue = selected.bh_q_value;
  document.getElementById("sus-selection-label").textContent =
    `${familyLabel} · ${maskLabel} · layers ${selected.band[0]}–${selected.band[1]}`;
  document.getElementById("sus-rho").textContent = formatSigned(rho, 3);
  document.getElementById("sus-p").textContent = formatFixed(selected.permutation_p_value, 4);
  document.getElementById("sus-q").textContent = Number.isFinite(qValue)
    ? formatFixed(qValue, 4)
    : "exploratory";
  document.getElementById("sus-partial").textContent = formatSigned(
    metrics.exposure_partial_spearman,
    3,
  );
  const interval = selected.bootstrap_95;
  const expectedSign = state.susMetric === "orthogonal_dissimilarity" ? -1 : 1;
  const intervalSupportsDirection = expectedSign > 0 ? interval[0] > 0 : interval[1] < 0;
  let interpretation;
  if (Number.isFinite(qValue) && qValue < 0.05 && rho * expectedSign > 0 && intervalSupportsDirection) {
    interpretation = "This view supports the expected outcome association after the configured multiplicity correction.";
  } else if (rho * expectedSign > 0) {
    interpretation = "The point estimate is in the expected direction, but uncertainty or multiplicity prevents a confirmatory claim.";
  } else {
    interpretation = state.susMetric === "orthogonal_dissimilarity"
      ? "This view does not point in the expected direction: lower dissimilarity does not rank higher recovery here."
      : "This view does not point in the expected direction: higher alignment does not rank higher recovery here.";
  }
  const predictorLabel = state.susMetric === "orthogonal_dissimilarity"
    ? SUS_PREDICTORS[state.susPredictor].replace("alignment", "dissimilarity")
    : SUS_PREDICTORS[state.susPredictor];
  document.getElementById("sus-interpretation").textContent =
    `${interpretation} Predictor: ${predictorLabel}. Bootstrap 95% [${formatSigned(interval[0], 2)}, ${formatSigned(interval[1], 2)}].`;
  renderSusceptibilityScatter(selected);
}

function renderHeatmap() {
  const container = document.getElementById("heatmap");
  container.replaceChildren();
  const rows = heatRows();
  const indexed = new Map(rows.map((row) => [`${row.layer}:${row.module}`, row]));
  const alignedValues = rows.flatMap((row) => [row.adam_cosine, row.adam_dimension_matched_cosine]);
  const deltaValues = rows.map((row) => row.adam_dimension_matched_cosine - row.adam_cosine);
  const limit = Math.max(...(state.heatMetric === "delta" ? deltaValues : alignedValues).map(Math.abs));

  container.append(el("span", { class: "heatmap-column-label" }, "layer"));
  MODULES.forEach((module) => container.append(el("span", { class: "heatmap-column-label" }, module.replace("_proj", ""))));

  for (let layer = 0; layer < 16; layer += 1) {
    container.append(el("span", { class: "heatmap-row-label" }, String(layer)));
    MODULES.forEach((module) => {
      const row = indexed.get(`${layer}:${module}`);
      const value = state.heatMetric === "full"
        ? row.adam_cosine
        : state.heatMetric === "matched"
          ? row.adam_dimension_matched_cosine
          : row.adam_dimension_matched_cosine - row.adam_cosine;
      const focus = state.heatFunction === "average" && module === "v_proj" && layer >= 8 && layer <= 11 && state.heatMetric !== "delta";
      const cell = el("div", { class: `heatmap-cell${focus ? " focus" : ""}`, tabIndex: 0 });
      cell.style.background = heatColor(value, limit);
      cell.setAttribute("aria-label", `layer ${layer}, ${module}, cosine ${formatFixed(value, 4)}`);
      const title = state.heatFunction === "average" ? "average across functions" : FUNCTION_LABELS[state.heatFunction];
      const metricLabel = state.heatMetric === "full" ? "full-group Adam cosine" : state.heatMetric === "matched" ? "65k-coordinate Adam cosine" : "matched minus full";
      bindTooltip(
        cell,
        `<b>${title}</b><br>layer ${layer} · ${module}<br>${metricLabel}: ${formatSigned(value, 4)}<br>parameters: ${row.parameter_count.toLocaleString()}`,
      );
      container.append(cell);
    });
  }

  document.getElementById("legend-min").textContent = formatSigned(-limit, 3);
  document.getElementById("legend-max").textContent = formatSigned(limit, 3);

  const copy = document.querySelector(".heatmap-copy");
  const tag = copy.querySelector(".heatmap-tag");
  const heading = copy.querySelector("h3");
  const paragraph = copy.querySelector("p");
  if (state.heatFunction === "average") {
    tag.textContent = "Strongest stable region";
    heading.innerHTML = "<code>v_proj</code> · layers 8–11";
    paragraph.innerHTML = "Average cosine is <b>0.047</b> on full groups and <b>0.043</b> after matching every group to 65,536 coordinates. The location survives the size/noise control.";
  } else {
    tag.textContent = "Per-function inspection";
    heading.innerHTML = `<code>${FUNCTION_LABELS[state.heatFunction]}</code>`;
    paragraph.textContent = "Inspect how this function contributes to the averaged pattern. Treat isolated bright cells cautiously; stability across adjacent layers and the matched view matters more.";
  }
}

function bindTooltip(node, html) {
  const tooltip = document.getElementById("tooltip");
  const position = (event) => {
    const x = Math.min(window.innerWidth - 280, event.clientX + 14);
    const y = Math.min(window.innerHeight - 120, event.clientY + 14);
    tooltip.style.left = `${Math.max(8, x)}px`;
    tooltip.style.top = `${Math.max(8, y)}px`;
  };
  const show = (event) => {
    tooltip.innerHTML = html;
    tooltip.classList.add("visible");
    if (event.clientX !== undefined) position(event);
    else {
      const rect = node.getBoundingClientRect();
      tooltip.style.left = `${Math.min(window.innerWidth - 280, rect.right + 8)}px`;
      tooltip.style.top = `${Math.min(window.innerHeight - 120, rect.top)}px`;
    }
  };
  const hide = () => tooltip.classList.remove("visible");
  node.addEventListener("mouseenter", show);
  node.addEventListener("mousemove", position);
  node.addEventListener("mouseleave", hide);
  node.addEventListener("focus", show);
  node.addEventListener("blur", hide);
}

function renderMatching() {
  const summary = state.data.summary;
  const same = summary.same_function_matching_mean;
  const cross = summary.cross_function_matching_mean;
  const scale = Math.max(same, cross) * 1.18;
  document.getElementById("same-value").textContent = formatFixed(same, 3);
  document.getElementById("cross-value").textContent = formatFixed(cross, 3);
  document.getElementById("gap-value").textContent = formatSigned(summary.matching_gap, 3);
  requestAnimationFrame(() => {
    document.getElementById("same-bar").style.width = `${(same / scale) * 100}%`;
    document.getElementById("cross-bar").style.width = `${(cross / scale) * 100}%`;
  });
}

function syncOutlierControlAvailability() {
  const activationView = state.outlierObject === "activations";
  document.getElementById("outlier-family-stack").hidden = !activationView;
  document.querySelectorAll("#outlier-variant-controls [data-weight-only='true']").forEach((button) => {
    button.disabled = activationView;
  });
  if (activationView && state.outlierVariant === "activation_rms_cap_1") {
    state.outlierVariant = "drop_top1_per_autograd_step";
    document.querySelectorAll("#outlier-variant-controls .control-button").forEach((button) => {
      button.classList.toggle(
        "active",
        button.dataset.outlierVariant === state.outlierVariant,
      );
    });
  }
}

function outlierSamplePayload(condition) {
  if (state.outlierObject === "weights") {
    const model = state.data.outliers.models[state.outlierModel];
    return model.sample_and_activation_outliers[
      `${condition}::${state.outlierMask}::all_modules`
    ];
  }
  const model = state.data.activationOutliers.models[state.outlierModel];
  return model.sample_outliers[
    `${condition}::${state.outlierMask}::${state.outlierFamily}`
  ];
}

function outlierPatternPayload() {
  if (state.outlierObject === "weights") {
    const model = state.data.outliers.models[state.outlierModel];
    return model.contrast_robustness[
      `cosine::${state.outlierMask}::${state.outlierControl}::${state.outlierVariant}`
    ];
  }
  const model = state.data.activationOutliers.models[state.outlierModel];
  return model.contrast_robustness[
    `${state.outlierFamily}::cosine::${state.outlierMask}::${state.outlierControl}::${state.outlierVariant}`
  ];
}

function renderOutlierLayerChart(pattern) {
  const svg = document.getElementById("outlier-layer-chart");
  svg.replaceChildren();
  const raw = pattern.raw_layer_profile;
  const robust = pattern.robust_layer_profile;
  const values = [...raw, ...robust, 0];
  let minimum = Math.min(...values);
  let maximum = Math.max(...values);
  const span = Math.max(1e-5, maximum - minimum);
  minimum -= span * 0.12;
  maximum += span * 0.12;
  const left = 54;
  const right = 738;
  const top = 20;
  const bottom = 247;
  const x = (index) => left + (index / 31) * (right - left);
  const y = (value) => bottom - ((value - minimum) / (maximum - minimum)) * (bottom - top);

  for (let index = 0; index < 5; index += 1) {
    const value = minimum + ((maximum - minimum) * index) / 4;
    const line = document.createElementNS(SVG_NS, "line");
    line.setAttribute("x1", left);
    line.setAttribute("x2", right);
    line.setAttribute("y1", y(value));
    line.setAttribute("y2", y(value));
    line.setAttribute("class", "outlier-chart-grid");
    svg.append(line);
    const label = document.createElementNS(SVG_NS, "text");
    label.setAttribute("x", left - 8);
    label.setAttribute("y", y(value) + 4);
    label.setAttribute("text-anchor", "end");
    label.setAttribute("class", "outlier-chart-axis-label");
    label.textContent = formatSigned(value, 3);
    svg.append(label);
  }
  if (minimum <= 0 && maximum >= 0) {
    const zero = document.createElementNS(SVG_NS, "line");
    zero.setAttribute("x1", left);
    zero.setAttribute("x2", right);
    zero.setAttribute("y1", y(0));
    zero.setAttribute("y2", y(0));
    zero.setAttribute("class", "outlier-chart-zero");
    svg.append(zero);
  }
  [0, 15, 31].forEach((layer) => {
    const label = document.createElementNS(SVG_NS, "text");
    label.setAttribute("x", x(layer));
    label.setAttribute("y", bottom + 25);
    label.setAttribute("text-anchor", layer === 0 ? "start" : layer === 31 ? "end" : "middle");
    label.setAttribute("class", "outlier-chart-axis-label");
    label.textContent = `layer ${layer}`;
    svg.append(label);
  });
  [[raw, "raw"], [robust, "robust"]].forEach(([profile, className]) => {
    const path = document.createElementNS(SVG_NS, "path");
    path.setAttribute(
      "d",
      profile.map((value, index) => `${index === 0 ? "M" : "L"}${x(index)},${y(value)}`).join(" "),
    );
    path.setAttribute("class", `outlier-chart-line ${className}`);
    svg.append(path);
  });
}

function renderOutlierSampleCard(prefix, payload) {
  const distributions = payload.scalar_distributions;
  const ess = distributions.norm_effective_sample_size.median;
  const topShare = distributions.top1_norm_mass_share.median;
  const ratioP95 = distributions.maximum_over_median.p95;
  document.getElementById(`${prefix}-ess`).textContent = formatFixed(ess, 1);
  document.getElementById(`${prefix}-tail`).textContent =
    `Largest sample: ${formatFixed(topShare * 100, 1)}% of norm mass · p95 max/median ${formatFixed(ratioP95, 1)}×`;
}

function renderClippingAblation() {
  const rows = state.data.clipping.runs.filter((row) => row.model_key === state.outlierModel);
  const container = document.getElementById("clipping-run-grid");
  container.replaceChildren();
  rows.forEach((row) => {
    const evaluation = row.adapted_evaluation;
    const adapter = row.adapter_vs_effective_batch_clip_1.global;
    const card = document.createElement("article");
    card.className = `clipping-run-card${row.run_key === "effective_batch_clip_1" ? " baseline" : ""}`;
    card.innerHTML = `
      <span>${row.run_key === "effective_batch_clip_1" ? "Reference" : "Ablation"}</span>
      <h5>${row.label}</h5>
      <div class="clipping-score"><strong>${Math.round(evaluation.freeform_generation_correct)} / 19</strong><small>exact λ</small></div>
      <div class="clipping-mini-grid">
        <div><b>${formatFixed(evaluation.code_choice_accuracy * 100, 1)}%</b><small>code choice</small></div>
        <div><b>${formatFixed(evaluation.language_choice_accuracy * 100, 1)}%</b><small>language</small></div>
        <div><b>${formatFixed(evaluation.freeform_nll, 3)}</b><small>lambda NLL</small></div>
        <div><b>${formatFixed(adapter.cosine, 3)}</b><small>adapter cosine</small></div>
      </div>`;
    container.append(card);
  });
}

function renderOutliers() {
  syncOutlierControlAvailability();
  const pattern = outlierPatternPayload();
  if (!pattern) throw new Error("Selected outlier pattern is unavailable");
  renderOutlierLayerChart(pattern);
  const maskLabel = state.outlierMask === "all_tokens" ? "all tokens" : "target predictors";
  const controlLabel = OUTLIER_CONTROL_LABELS[state.outlierControl];
  document.getElementById("outlier-chart-kicker").textContent = `Cosine · ${maskLabel} · ${OUTLIER_VARIANT_LABELS[state.outlierVariant]}`;
  document.getElementById("outlier-chart-title").textContent = `Matched minus ${controlLabel}`;
  document.getElementById("outlier-layer-rho").textContent = formatFixed(pattern.layer_profile_spearman, 3);
  const localRho = state.outlierObject === "weights"
    ? pattern.median_module_layer_spearman
    : pattern.median_interface_layer_spearman;
  document.getElementById("outlier-interface-rho").textContent = formatFixed(localRho, 3);
  document.getElementById("outlier-top-overlap").textContent =
    `${Math.round(pattern.top_quartile_layer_overlap_fraction * 8)} / 8`;
  document.getElementById("outlier-gap-shift").textContent =
    `${formatSigned(pattern.raw_mean, 4)} → ${formatSigned(pattern.robust_mean, 4)}`;

  const io = outlierSamplePayload("regression_correct");
  const matched = outlierSamplePayload("reflection_freeform");
  const control = outlierSamplePayload(state.outlierControl);
  renderOutlierSampleCard("outlier-io", io);
  renderOutlierSampleCard("outlier-match", matched);
  renderOutlierSampleCard("outlier-control", control);
  renderClippingAblation();

  const controlEss = control.scalar_distributions.norm_effective_sample_size.median;
  const positivePersists = Math.sign(pattern.raw_mean) === Math.sign(pattern.robust_mean);
  const robustDescription = positivePersists ? "keeps the contrast's sign" : "changes the contrast's sign";
  document.getElementById("outlier-bottomline").textContent =
    `The selected control has median effective sample size ${formatFixed(controlEss, 1)}/64. `
    + `${OUTLIER_VARIANT_LABELS[state.outlierVariant]} ${robustDescription}, with layer-profile ρ ${formatFixed(pattern.layer_profile_spearman, 3)}. `
    + "This tests whether a few high-norm examples carry the pattern; it does not make the control semantically neutral.";
}

function verifyData() {
  const order = functionOrder();
  if (order.length !== 7) throw new Error(`Expected seven functions, found ${order.length}`);
  if (state.data.similarity.group_metrics.length !== 784) {
    throw new Error("Expected 784 group-metric rows");
  }
  if (state.data.similarity.global_matching.length !== 49) {
    throw new Error("Expected 49 global matching rows");
  }
  order.forEach((id) => {
    if (!state.data.finetunes[id] || !state.data.base[id]) throw new Error(`Missing outcome for ${id}`);
  });
  if (state.data.activation) {
    const vectorCount = Object.keys(state.data.activation.vectors).length;
    const activationVectors = state.data.activation.model_manifest?.vectors_per_batch ?? 0;
    const weightVectors = state.data.activation.weight_gradient_manifest?.vectors_per_batch ?? 0;
    const omitted = state.data.activation.omitted_zero_vector_keys?.length ?? 0;
    const expectedVectors = activationVectors + weightVectors - omitted;
    if (activationVectors > 0 && vectorCount !== expectedVectors) {
      throw new Error(`Expected ${expectedVectors.toLocaleString()} summaries, found ${vectorCount}`);
    }
    if (activationVectors === 0 && vectorCount < 380) {
      throw new Error("Expected all residual-width activation-gradient mask summaries");
    }
  }
  if (!state.data.outliers?.models?.["olmo2-7b"] || !state.data.outliers?.models?.["olmo3-7b"]) {
    throw new Error("Expected both weight-gradient outlier models");
  }
  if (
    !state.data.activationOutliers?.models?.["olmo2-7b"]
    || !state.data.activationOutliers?.models?.["olmo3-7b"]
  ) {
    throw new Error("Expected both activation-gradient outlier models");
  }
  if (state.data.clipping?.runs?.length !== 8) {
    throw new Error("Expected eight clipping-ablation runs");
  }
}

function updatePaperControlAvailability() {
  document.querySelectorAll("#paper-model-controls .model-slider-button").forEach((button) => {
    const entry = paperModelEntry(button.dataset.paperModel);
    button.disabled = !entry?.available;
    button.title = entry?.available ? "" : "This model measurement has not been exported yet";
  });
  if (!state.data.activation) return;
  document.querySelectorAll("#paper-family-controls .control-button").forEach((button) => {
    const rows = paperInterfaceRows(button.dataset.paperFamily);
    const available = rows.every((row) => {
      const point = row.points[0];
      return Object.hasOwn(
        state.data.activation.vectors,
        `layer_${String(point.sourceLayer).padStart(2, "0")}__${point.sourceInterface}__target_predictors`,
      );
    });
    button.disabled = !available;
    button.title = available ? "" : "Expanded measurement is still running";
  });
  document.querySelectorAll("#paper-mask-controls .control-button").forEach((button) => {
    const mask = button.dataset.paperMask;
    const available = Object.hasOwn(
      state.data.activation.vectors,
      `layer_00__mlp_output__${mask}`,
    );
    button.disabled = !available;
    button.title = available ? "" : "This token-position measurement is still running";
  });
  const metricButton = document.querySelector(
    "#paper-metric-controls [data-paper-metric='inner']",
  );
  const metricExample = state.data.activation.vectors.layer_00__mlp_output__target_predictors;
  const metricAvailable = Boolean(
    metricExample?.frobenius_inner_product
      && metricExample?.code_reflection?.frobenius_inner_product,
  );
  metricButton.disabled = !metricAvailable;
  metricButton.title = metricAvailable ? "" : "Inner-product reduction is still running";
  const projectionButton = document.querySelector(
    "#paper-metric-controls [data-paper-metric='projection']",
  );
  const projectionAvailable = Boolean(
    metricExample?.io_projection
      && metricExample?.code_reflection?.io_projection,
  );
  projectionButton.disabled = !projectionAvailable;
  projectionButton.title = projectionAvailable ? "" : "Projection reduction is still running";
  const dissimilarityButton = document.querySelector(
    "#paper-metric-controls [data-paper-metric='dissimilarity']",
  );
  const dissimilarityAvailable = Boolean(
    metricExample?.orthogonal_dissimilarity
      && metricExample?.code_reflection?.orthogonal_dissimilarity,
  );
  dissimilarityButton.disabled = !dissimilarityAvailable;
  dissimilarityButton.title = dissimilarityAvailable
    ? ""
    : "Orthogonal-dissimilarity reduction is still running";
  const pretrainingButton = document.querySelector(
    "#paper-comparison-controls [data-paper-comparison='pretraining']",
  );
  const example = state.data.activation.vectors.layer_00__mlp_output__target_predictors;
  const pretrainingAvailable = Boolean(
    example?.controls?.random_pretraining_documents
      && example?.pooled_256_example?.controls?.random_pretraining_documents
      && example?.code_reflection?.controls?.random_pretraining_documents
      && example?.code_reflection?.pooled_256_example?.controls?.random_pretraining_documents,
  );
  pretrainingButton.disabled = !pretrainingAvailable;
  pretrainingButton.title = pretrainingAvailable
    ? ""
    : "OLMo pretraining-document control is still running";
  document.querySelectorAll("#sus-metric-controls .control-button").forEach((button) => {
    const metric = button.dataset.susMetric;
    const available = state.data.susceptibility?.all_rows?.some(
      (row) => row.metric === metric,
    );
    button.disabled = !available;
    button.title = available ? "" : `${button.textContent} analysis is still running`;
  });
}

async function initialize() {
  setupStaticInteractions();
  const searchParams = new URLSearchParams(window.location.search);
  const requestedView = searchParams.get("view");
  const requestedModel = searchParams.get("model");
  const requestedSection = [
    "paper-mechanism",
    "outliers",
    "susceptibility",
    "results",
    "localization",
    "verdict",
  ].includes(requestedView)
    ? document.getElementById(requestedView)
    : null;
  requestedSection?.scrollIntoView({ block: "start" });
  try {
    state.data = await loadData();
    const requestedModelEntry = paperModelEntry(requestedModel);
    const initialModel = requestedModelEntry?.available
      ? requestedModel
      : state.data.activationModels.default_model;
    await activatePaperModel(initialModel, false);
    verifyData();
    updatePaperControlAvailability();
    renderOutcomes();
    buildFunctionControls();
    renderScatter();
    renderHeatmap();
    renderMatching();
    if (state.data.activation) {
      renderPaperActivation();
      renderWeightSketchValidation();
    }
    if (state.data.susceptibility) renderSusceptibility();
    renderOutliers();
    requestedSection?.scrollIntoView({ block: "start" });
  } catch (error) {
    console.error(error);
    showLoadError(error);
  }
}

initialize();
