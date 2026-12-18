import rawModel from "./churn_model.json";

export interface CustomerInput {
  gender: "Male" | "Female";
  SeniorCitizen: "Yes" | "No";
  Partner: "Yes" | "No";
  Dependents: "Yes" | "No";
  tenure: number;
  PhoneService: "Yes" | "No";
  MultipleLines: "Yes" | "No" | "No phone service";
  InternetService: "Fiber optic" | "DSL" | "No";
  OnlineSecurity: "Yes" | "No" | "No internet service";
  OnlineBackup: "Yes" | "No" | "No internet service";
  DeviceProtection: "Yes" | "No" | "No internet service";
  TechSupport: "Yes" | "No" | "No internet service";
  StreamingTV: "Yes" | "No" | "No internet service";
  StreamingMovies: "Yes" | "No" | "No internet service";
  Contract: "Month-to-month" | "One year" | "Two year";
  PaperlessBilling: "Yes" | "No";
  PaymentMethod:
    | "Electronic check"
    | "Mailed check"
    | "Bank transfer (automatic)"
    | "Credit card (automatic)";
  MonthlyCharges: number;
  TotalCharges: number | null;
}

export interface RiskFactor {
  label: string;
  direction: "risk" | "safe";
  detail: string;
}

export interface PredictionResult {
  probability: number;
  percent: number;
  prediction: 0 | 1;
  riskLevel: "Tinggi" | "Sedang" | "Rendah";
  threshold: number;
  modelName: string;
  factors: RiskFactor[];
  recommendation: string;
}

interface TreeData {
  f: number[];
  t: number[];
  l: number[];
  r: number[];
  v: number[];
}

interface ExportedModel {
  model_name: string;
  threshold: number;
  learning_rate: number;
  init_score: number;
  numeric: {
    cols: string[];
    medians: number[];
    means: number[];
    scales: number[];
  };
  categorical: {
    cols: string[];
    most_frequent: string[];
    categories: string[][];
  };
  metrics: {
    test_roc_auc: number;
    test_pr_auc: number;
    test_f1: number;
    test_recall: number;
    test_precision: number;
    test_accuracy: number;
  };
  top_features: { feature: string; importance: number }[];
  trees: TreeData[];
}

const model = rawModel as ExportedModel;

export const MODEL_INFO = {
  name: model.model_name,
  threshold: model.threshold,
  metrics: model.metrics,
  topFeatures: model.top_features,
  treeCount: model.trees.length,
};

export function normalizeCustomerInput(input: CustomerInput): CustomerInput {
  const normalized = { ...input };
  if (normalized.PhoneService === "No") {
    normalized.MultipleLines = "No phone service";
  } else if (normalized.MultipleLines === "No phone service") {
    normalized.MultipleLines = "No";
  }

  if (normalized.InternetService === "No") {
    normalized.OnlineSecurity = "No internet service";
    normalized.OnlineBackup = "No internet service";
    normalized.DeviceProtection = "No internet service";
    normalized.TechSupport = "No internet service";
    normalized.StreamingTV = "No internet service";
    normalized.StreamingMovies = "No internet service";
  } else {
    const internetFields = [
      "OnlineSecurity",
      "OnlineBackup",
      "DeviceProtection",
      "TechSupport",
      "StreamingTV",
      "StreamingMovies",
    ] as const;
    for (const field of internetFields) {
      if (normalized[field] === "No internet service") {
        normalized[field] = "No";
      }
    }
  }
  return normalized;
}

function buildFactors(input: CustomerInput): RiskFactor[] {
  const factors: RiskFactor[] = [];

  if (input.Contract === "Month-to-month") {
    factors.push({
      label: "Kontrak bulanan",
      direction: "risk",
      detail: "Pelanggan bebas berhenti kapan saja tanpa penalti; segmen ini punya tingkat churn 42,7%.",
    });
  } else if (input.Contract === "Two year") {
    factors.push({
      label: "Kontrak 2 tahun",
      direction: "safe",
      detail: "Komitmen jangka panjang menurunkan risiko cabut sangat drastis (churn rata-rata 2,8%).",
    });
  } else {
    factors.push({
      label: "Kontrak 1 tahun",
      direction: "safe",
      detail: "Lebih stabil dibanding bulanan (churn rata-rata 11,3%).",
    });
  }

  if (input.tenure <= 12) {
    factors.push({
      label: `Pelanggan baru (${input.tenure} bulan)`,
      direction: "risk",
      detail: "Pelanggan yang cabut mayoritas masih di tahun pertama (median 10 bulan).",
    });
  } else if (input.tenure >= 36) {
    factors.push({
      label: `Pelanggan lama (${input.tenure} bulan)`,
      direction: "safe",
      detail: "Sudah melewati fase rawan dan cenderung loyal.",
    });
  }

  if (input.InternetService === "Fiber optic") {
    factors.push({
      label: "Layanan Fiber optic",
      direction: "risk",
      detail: "Segmen Fiber optic punya tagihan lebih tinggi dan tingkat churn 41,9%.",
    });
  } else if (input.InternetService === "No") {
    factors.push({
      label: "Tanpa layanan internet",
      direction: "safe",
      detail: "Biaya bulanan rendah dan tingkat churn hanya 7,4%.",
    });
  }

  if (input.InternetService !== "No" && input.OnlineSecurity === "No" && input.TechSupport === "No") {
    factors.push({
      label: "Tanpa keamanan & dukungan teknis",
      direction: "risk",
      detail: "Ketiadaan Online Security dan Tech Support berkorelasi kuat dengan churn.",
    });
  } else if (input.OnlineSecurity === "Yes" || input.TechSupport === "Yes") {
    factors.push({
      label: "Memakai layanan proteksi/dukungan",
      direction: "safe",
      detail: "Pelanggan dengan fitur tambahan cenderung lebih betah bertahan.",
    });
  }

  if (input.PaymentMethod === "Electronic check") {
    factors.push({
      label: "Bayar via Electronic check",
      direction: "risk",
      detail: "Pembayaran manual via electronic check lebih sering disertai churn dibanding auto-debit.",
    });
  } else if (input.PaymentMethod.includes("automatic")) {
    factors.push({
      label: "Pembayaran otomatis",
      direction: "safe",
      detail: "Auto-debit kartu kredit/transfer bank mengurangi gesekan pembayaran bulanan.",
    });
  }

  if (input.MonthlyCharges >= 75) {
    factors.push({
      label: `Tagihan bulanan tinggi ($${input.MonthlyCharges.toFixed(2)})`,
      direction: "risk",
      detail: "Di atas median tagihan pelanggan yang bertahan ($64,43).",
    });
  }

  return factors.slice(0, 4);
}

export function predictChurn(rawInput: CustomerInput): PredictionResult {
  const input = normalizeCustomerInput(rawInput);
  const vec: number[] = [];

  for (let i = 0; i < model.numeric.cols.length; i++) {
    const col = model.numeric.cols[i] as keyof CustomerInput;
    const rawVal = input[col];
    const numVal =
      rawVal === null || rawVal === undefined || Number.isNaN(Number(rawVal))
        ? model.numeric.medians[i]
        : Number(rawVal);
    vec.push((numVal - model.numeric.means[i]) / model.numeric.scales[i]);
  }

  for (let i = 0; i < model.categorical.cols.length; i++) {
    const col = model.categorical.cols[i] as keyof CustomerInput;
    const rawVal = input[col];
    const strVal = rawVal ? String(rawVal) : model.categorical.most_frequent[i];
    const cats = model.categorical.categories[i];
    for (let j = 0; j < cats.length; j++) {
      vec.push(strVal === cats[j] ? 1.0 : 0.0);
    }
  }

  let score = model.init_score;
  const lr = model.learning_rate;
  for (let i = 0; i < model.trees.length; i++) {
    const tr = model.trees[i];
    let node = 0;
    while (tr.l[node] !== -1) {
      // Match scikit-learn DecisionTree float32 split comparison exactly
      if (Math.fround(vec[tr.f[node]]) <= tr.t[node]) {
        node = tr.l[node];
      } else {
        node = tr.r[node];
      }
    }
    score += lr * tr.v[node];
  }

  const probability = 1.0 / (1.0 + Math.exp(-score));
  const percent = Math.round(probability * 1000) / 10;
  const prediction: 0 | 1 = probability >= model.threshold ? 1 : 0;

  let riskLevel: "Tinggi" | "Sedang" | "Rendah";
  let recommendation: string;

  if (probability >= 0.55) {
    riskLevel = "Tinggi";
    recommendation =
      "Prioritas retensi segera: hubungi pelanggan, tawarkan migrasi ke kontrak 1 tahun dengan diskon tagihan atau gratis Online Security & Tech Support selama 3 bulan.";
  } else if (probability >= model.threshold) {
    riskLevel = "Sedang";
    recommendation =
      "Masuk daftar pantau aktif (melewati batas alarm 33%): kirim penawaran loyalitas ringan atau cek kepuasan layanan internet sebelum siklus tagihan berikutnya.";
  } else {
    riskLevel = "Rendah";
    recommendation =
      "Kondisi relatif aman: pertahankan kualitas layanan rutin tanpa perlu insentif diskon besar.";
  }

  return {
    probability,
    percent,
    prediction,
    riskLevel,
    threshold: model.threshold,
    modelName: model.model_name,
    factors: buildFactors(input),
    recommendation,
  };
}
