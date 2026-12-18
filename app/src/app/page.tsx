"use client";

import { useState, useCallback, useRef } from "react";
import {
  CustomerInput,
  MODEL_INFO,
  PredictionResult,
  predictChurn,
} from "@/lib/predict";

interface PresetItem {
  label: string;
  meta: string;
  tone: "high" | "med" | "low";
  data: CustomerInput;
}

const PRESETS: Record<string, PresetItem> = {
  highRisk: {
    label: "Pelanggan Baru Rawan Cabut",
    meta: "3 bln · Kontrak bulanan · Fiber · $94,50",
    tone: "high",
    data: {
      gender: "Female",
      SeniorCitizen: "No",
      Partner: "No",
      Dependents: "No",
      tenure: 3,
      PhoneService: "Yes",
      MultipleLines: "No",
      InternetService: "Fiber optic",
      OnlineSecurity: "No",
      OnlineBackup: "No",
      DeviceProtection: "No",
      TechSupport: "No",
      StreamingTV: "Yes",
      StreamingMovies: "Yes",
      Contract: "Month-to-month",
      PaperlessBilling: "Yes",
      PaymentMethod: "Electronic check",
      MonthlyCharges: 94.5,
      TotalCharges: 283.5,
    },
  },
  mediumRisk: {
    label: "Kontrak Bulanan DSL",
    meta: "14 bln · Kontrak bulanan · DSL · $54,00",
    tone: "med",
    data: {
      gender: "Male",
      SeniorCitizen: "No",
      Partner: "Yes",
      Dependents: "No",
      tenure: 14,
      PhoneService: "Yes",
      MultipleLines: "No",
      InternetService: "DSL",
      OnlineSecurity: "No",
      OnlineBackup: "Yes",
      DeviceProtection: "No",
      TechSupport: "No",
      StreamingTV: "No",
      StreamingMovies: "No",
      Contract: "Month-to-month",
      PaperlessBilling: "Yes",
      PaymentMethod: "Mailed check",
      MonthlyCharges: 54.0,
      TotalCharges: 756.0,
    },
  },
  loyal: {
    label: "Pelanggan Setia 2 Tahun",
    meta: "54 bln · Kontrak 2 thn · Proteksi lengkap",
    tone: "low",
    data: {
      gender: "Male",
      SeniorCitizen: "No",
      Partner: "Yes",
      Dependents: "Yes",
      tenure: 54,
      PhoneService: "Yes",
      MultipleLines: "Yes",
      InternetService: "DSL",
      OnlineSecurity: "Yes",
      OnlineBackup: "Yes",
      DeviceProtection: "Yes",
      TechSupport: "Yes",
      StreamingTV: "No",
      StreamingMovies: "No",
      Contract: "Two year",
      PaperlessBilling: "No",
      PaymentMethod: "Bank transfer (automatic)",
      MonthlyCharges: 66.5,
      TotalCharges: 3591.0,
    },
  },
};

const FEATURE_LABELS: Record<string, string> = {
  "Contract_Month-to-month": "Kontrak Bulanan (Month-to-month)",
  tenure: "Lama Langganan (bulan)",
  MonthlyCharges: "Tagihan Bulanan ($)",
  "InternetService_Fiber optic": "Internet Fiber Optic",
  TotalCharges: "Total Tagihan ($)",
  OnlineSecurity_No: "Tanpa Online Security",
  TechSupport_No: "Tanpa Tech Support",
  "PaymentMethod_Electronic check": "Bayar via Electronic Check",
};

const EXPERIMENT_FIGURES = [
  {
    src: "/figures/eda_target_distribution.png",
    caption: "Gambar 1. Distribusi Target Churn (7.043 pelanggan: 73,5% bertahan vs 26,5% cabut).",
  },
  {
    src: "/figures/eda_churn_by_contract_internet.png",
    caption: "Gambar 2. Tingkat Churn berdasarkan jenis kontrak dan layanan internet.",
  },
  {
    src: "/figures/eda_numeric_distributions.png",
    caption: "Gambar 3. Sebaran fitur numerik (lama langganan, tagihan bulanan, total tagihan).",
  },
  {
    src: "/figures/model_comparison_cv.png",
    caption: "Gambar 4. Perbandingan 4 model pada 5-Fold Stratified Cross-Validation.",
  },
  {
    src: "/figures/test_roc_pr_curves.png",
    caption: "Gambar 5. Kurva ROC dan Precision-Recall pada Test Set (1.409 pelanggan).",
  },
  {
    src: "/figures/best_model_confusion_and_importance.png",
    caption: "Gambar 6. Confusion Matrix (threshold 0,33) dan Feature Importance Gradient Boosting.",
  },
];

export default function HomePage() {
  const [activePreset, setActivePreset] = useState<string | null>("highRisk");
  const [form, setForm] = useState<CustomerInput>(PRESETS.highRisk.data);
  const [result, setResult] = useState<PredictionResult>(() =>
    predictChurn(PRESETS.highRisk.data)
  );
  const [syncMode, setSyncMode] = useState<"live" | "api">("live");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const resultRef = useRef<HTMLElement | null>(null);

  const runApiPrediction = useCallback(async (payload: CustomerInput) => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        setError(data.error || "Gagal menghitung prediksi via API.");
      } else {
        setResult(data as PredictionResult);
        setSyncMode("api");
      }
    } catch {
      setError("Koneksi ke API gagal; menampilkan hasil inferensi lokal.");
      setResult(predictChurn(payload));
      setSyncMode("live");
    } finally {
      setLoading(false);
    }
  }, []);

  function updateField<K extends keyof CustomerInput>(
    key: K,
    value: CustomerInput[K]
  ) {
    setActivePreset(null);
    setForm((prev) => {
      const next = { ...prev, [key]: value };
      if (key === "tenure" || key === "MonthlyCharges") {
        const t = key === "tenure" ? Number(value) : prev.tenure;
        const m = key === "MonthlyCharges" ? Number(value) : prev.MonthlyCharges;
        next.TotalCharges = Math.round(t * m * 100) / 100;
      }
      if (key === "InternetService" && value === "No") {
        next.OnlineSecurity = "No internet service";
        next.OnlineBackup = "No internet service";
        next.DeviceProtection = "No internet service";
        next.TechSupport = "No internet service";
        next.StreamingTV = "No internet service";
        next.StreamingMovies = "No internet service";
      } else if (
        key === "InternetService" &&
        prev.InternetService === "No" &&
        value !== "No"
      ) {
        next.OnlineSecurity = "No";
        next.OnlineBackup = "No";
        next.DeviceProtection = "No";
        next.TechSupport = "No";
        next.StreamingTV = "No";
        next.StreamingMovies = "No";
      }
      if (key === "PhoneService" && value === "No") {
        next.MultipleLines = "No phone service";
      } else if (
        key === "PhoneService" &&
        value === "Yes" &&
        prev.MultipleLines === "No phone service"
      ) {
        next.MultipleLines = "No";
      }
      setResult(predictChurn(next));
      setSyncMode("live");
      setError(null);
      return next;
    });
  }

  function applyPreset(key: string) {
    const preset = PRESETS[key];
    if (!preset) return;
    setActivePreset(key);
    setForm(preset.data);
    setResult(predictChurn(preset.data));
    void runApiPrediction(preset.data);
  }

  function scrollToResult() {
    resultRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    void runApiPrediction(form);
    if (typeof window !== "undefined" && window.innerWidth <= 900) {
      scrollToResult();
    }
  }

  const riskClass =
    result.riskLevel === "Tinggi"
      ? "high"
      : result.riskLevel === "Sedang"
      ? "med"
      : "low";

  const hasInternet = form.InternetService !== "No";
  const thresholdPct = Math.round(result.threshold * 100);

  return (
    <>
      <header className="site-header">
        <div className="container header-inner">
          <div className="brand-wrap">
            <span className="brand-mark" aria-hidden="true">
              <svg
                width="18"
                height="18"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.2"
                strokeLinecap="round"
                strokeLinejoin="round"
              >
                <path d="M3 12h4l3-7 4 14 3-7h4" />
              </svg>
            </span>
            <div className="brand-text">
              <span className="brand">Telco Churn Predictor</span>
              <span className="brand-sub">
                Proyek UAS Machine Learning · IBM Telco Dataset
              </span>
            </div>
          </div>

          <nav className="header-nav" aria-label="Navigasi utama">
            <a className="nav-link" href="#simulator">
              Simulator
            </a>
            <a className="nav-link" href="#evaluasi-model">
              Evaluasi Model
            </a>
            <span className="model-pill" title="Performa ROC-AUC pada Test Set">
              <span className="model-pill-dot" aria-hidden="true" />
              AUC {MODEL_INFO.metrics.test_roc_auc.toFixed(3)}
            </span>
          </nav>
        </div>
      </header>

      <main className="container">
        <section className="hero" id="simulator">
          <div className="hero-eyebrow">
            Gradient Boosting · 150 Pohon · Batas Alarm {thresholdPct}%
          </div>
          <h1>Prediksi risiko pelanggan berhenti langganan</h1>
          <p className="hero-desc">
            Atur profil pelanggan di bawah atau pilih skenario cepat. Skor risiko,
            faktor pemicu, dan rekomendasi retensi langsung diperbarui secara
            real-time.
          </p>

          <div className="preset-section">
            <span className="preset-label">Skenario coba cepat</span>
            <div className="preset-grid">
              {Object.entries(PRESETS).map(([key, item]) => (
                <button
                  key={key}
                  type="button"
                  className={`preset-card ${activePreset === key ? "active" : ""}`}
                  onClick={() => applyPreset(key)}
                  aria-pressed={activePreset === key}
                >
                  <div className="preset-card-head">
                    <span className="preset-card-title">{item.label}</span>
                    <span
                      className={`preset-dot ${item.tone}`}
                      aria-hidden="true"
                    />
                  </div>
                  <span className="preset-card-meta">{item.meta}</span>
                </button>
              ))}
            </div>
          </div>
        </section>

        <section className="workbench" aria-label="Formulir dan hasil prediksi">
          <form className="panel" onSubmit={handleSubmit}>
            {/* Bagian 1: Faktor paling dominan */}
            <div className="form-group-block">
              <h2 className="section-heading">1. Kontrak &amp; tagihan utama</h2>
              <p className="section-sub">
                Tiga faktor paling berpengaruh terhadap keputusan berhenti langganan.
              </p>

              <div className="field-stack">
                <div className="field">
                  <span className="field-title">Jenis kontrak</span>
                  <div className="seg-group" role="group" aria-label="Jenis kontrak">
                    {(
                      [
                        ["Month-to-month", "Bulanan"],
                        ["One year", "1 Tahun"],
                        ["Two year", "2 Tahun"],
                      ] as const
                    ).map(([val, label]) => (
                      <button
                        key={val}
                        type="button"
                        className={`seg-btn ${form.Contract === val ? "active" : ""}`}
                        onClick={() => updateField("Contract", val)}
                        aria-pressed={form.Contract === val}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="field">
                  <div className="field-label-row">
                    <label htmlFor="tenure">Lama langganan</label>
                    <span className="value-chip">{form.tenure} bulan</span>
                  </div>
                  <div className="slider-row">
                    <input
                      type="range"
                      className="range-slider"
                      min={0}
                      max={72}
                      step={1}
                      value={form.tenure}
                      aria-label="Geser lama langganan"
                      onChange={(e) => updateField("tenure", Number(e.target.value))}
                    />
                    <input
                      id="tenure"
                      type="number"
                      className="slider-number"
                      min={0}
                      max={72}
                      value={form.tenure}
                      onChange={(e) => updateField("tenure", Number(e.target.value))}
                    />
                  </div>
                </div>

                <div className="field">
                  <div className="field-label-row">
                    <label htmlFor="monthly">Tagihan bulanan (USD)</label>
                    <span className="value-chip">
                      ${form.MonthlyCharges.toFixed(2)}/bln
                    </span>
                  </div>
                  <div className="slider-row">
                    <input
                      type="range"
                      className="range-slider"
                      min={18}
                      max={120}
                      step={0.5}
                      value={Math.min(120, Math.max(18, form.MonthlyCharges))}
                      aria-label="Geser tagihan bulanan"
                      onChange={(e) =>
                        updateField("MonthlyCharges", Number(e.target.value))
                      }
                    />
                    <input
                      id="monthly"
                      type="number"
                      className="slider-number"
                      min={18}
                      max={150}
                      step="0.5"
                      value={form.MonthlyCharges}
                      onChange={(e) =>
                        updateField("MonthlyCharges", Number(e.target.value))
                      }
                    />
                  </div>
                </div>

                <div className="field">
                  <div className="field-label-row">
                    <label htmlFor="total">Total tagihan akumulasi (USD)</label>
                    <span className="field-hint">Otomatis dari lama × bulanan</span>
                  </div>
                  <input
                    id="total"
                    type="number"
                    min={0}
                    max={10000}
                    step="1"
                    value={form.TotalCharges ?? 0}
                    onChange={(e) =>
                      updateField("TotalCharges", Number(e.target.value))
                    }
                  />
                </div>
              </div>
            </div>

            {/* Bagian 2: Layanan Internet & Proteksi Inti */}
            <div className="form-group-block">
              <h2 className="section-heading">2. Layanan internet &amp; proteksi</h2>
              <p className="section-sub">
                Pengguna Fiber optic tanpa proteksi cenderung jauh lebih rawan churn.
              </p>

              <div className="field-stack">
                <div className="field">
                  <span className="field-title">Layanan internet</span>
                  <div
                    className="seg-group"
                    role="group"
                    aria-label="Layanan internet"
                  >
                    {(
                      [
                        ["Fiber optic", "Fiber optic"],
                        ["DSL", "DSL"],
                        ["No", "Tanpa internet"],
                      ] as const
                    ).map(([val, label]) => (
                      <button
                        key={val}
                        type="button"
                        className={`seg-btn ${
                          form.InternetService === val ? "active" : ""
                        }`}
                        onClick={() => updateField("InternetService", val)}
                        aria-pressed={form.InternetService === val}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="field-grid">
                  <div className="field">
                    <span className="field-title">Keamanan online</span>
                    <div className="seg-group seg-2">
                      {(["No", "Yes"] as const).map((val) => (
                        <button
                          key={val}
                          type="button"
                          disabled={!hasInternet}
                          className={`seg-btn ${
                            hasInternet && form.OnlineSecurity === val
                              ? "active"
                              : ""
                          }`}
                          onClick={() => updateField("OnlineSecurity", val)}
                        >
                          {val === "Yes" ? "Aktif" : "Tidak"}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="field">
                    <span className="field-title">Dukungan teknis</span>
                    <div className="seg-group seg-2">
                      {(["No", "Yes"] as const).map((val) => (
                        <button
                          key={val}
                          type="button"
                          disabled={!hasInternet}
                          className={`seg-btn ${
                            hasInternet && form.TechSupport === val
                              ? "active"
                              : ""
                          }`}
                          onClick={() => updateField("TechSupport", val)}
                        >
                          {val === "Yes" ? "Aktif" : "Tidak"}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="field">
                    <label htmlFor="payment">Metode pembayaran</label>
                    <select
                      id="payment"
                      value={form.PaymentMethod}
                      onChange={(e) =>
                        updateField(
                          "PaymentMethod",
                          e.target.value as CustomerInput["PaymentMethod"]
                        )
                      }
                    >
                      <option value="Electronic check">Electronic check</option>
                      <option value="Mailed check">Mailed check</option>
                      <option value="Bank transfer (automatic)">
                        Transfer bank (otomatis)
                      </option>
                      <option value="Credit card (automatic)">
                        Kartu kredit (otomatis)
                      </option>
                    </select>
                  </div>

                  <div className="field">
                    <span className="field-title">Tagihan digital (paperless)</span>
                    <div className="seg-group seg-2">
                      {(["No", "Yes"] as const).map((val) => (
                        <button
                          key={val}
                          type="button"
                          className={`seg-btn ${
                            form.PaperlessBilling === val ? "active" : ""
                          }`}
                          onClick={() => updateField("PaperlessBilling", val)}
                        >
                          {val === "Yes" ? "Ya" : "Tidak"}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            </div>

            {/* Bagian 3: Accordion Fitur Tambahan */}
            <div className="form-group-block">
              <button
                type="button"
                className="accordion-toggle"
                onClick={() => setShowAdvanced((v) => !v)}
                aria-expanded={showAdvanced}
              >
                <span>3. Detail tambahan (profil &amp; add-on)</span>
                <span className="accordion-meta">
                  10 fitur · {showAdvanced ? "Tutup ▲" : "Buka ▼"}
                </span>
              </button>

              {showAdvanced && (
                <div className="accordion-content field-grid">
                  <div className="field">
                    <label htmlFor="backup">Backup online</label>
                    <select
                      id="backup"
                      disabled={!hasInternet}
                      value={form.OnlineBackup}
                      onChange={(e) =>
                        updateField(
                          "OnlineBackup",
                          e.target.value as CustomerInput["OnlineBackup"]
                        )
                      }
                    >
                      {!hasInternet ? (
                        <option value="No internet service">
                          Tidak ada internet
                        </option>
                      ) : (
                        <>
                          <option value="No">Tidak</option>
                          <option value="Yes">Ya</option>
                        </>
                      )}
                    </select>
                  </div>

                  <div className="field">
                    <label htmlFor="device">Proteksi perangkat</label>
                    <select
                      id="device"
                      disabled={!hasInternet}
                      value={form.DeviceProtection}
                      onChange={(e) =>
                        updateField(
                          "DeviceProtection",
                          e.target.value as CustomerInput["DeviceProtection"]
                        )
                      }
                    >
                      {!hasInternet ? (
                        <option value="No internet service">
                          Tidak ada internet
                        </option>
                      ) : (
                        <>
                          <option value="No">Tidak</option>
                          <option value="Yes">Ya</option>
                        </>
                      )}
                    </select>
                  </div>

                  <div className="field">
                    <label htmlFor="tv">Streaming TV</label>
                    <select
                      id="tv"
                      disabled={!hasInternet}
                      value={form.StreamingTV}
                      onChange={(e) =>
                        updateField(
                          "StreamingTV",
                          e.target.value as CustomerInput["StreamingTV"]
                        )
                      }
                    >
                      {!hasInternet ? (
                        <option value="No internet service">
                          Tidak ada internet
                        </option>
                      ) : (
                        <>
                          <option value="No">Tidak</option>
                          <option value="Yes">Ya</option>
                        </>
                      )}
                    </select>
                  </div>

                  <div className="field">
                    <label htmlFor="movies">Streaming film</label>
                    <select
                      id="movies"
                      disabled={!hasInternet}
                      value={form.StreamingMovies}
                      onChange={(e) =>
                        updateField(
                          "StreamingMovies",
                          e.target.value as CustomerInput["StreamingMovies"]
                        )
                      }
                    >
                      {!hasInternet ? (
                        <option value="No internet service">
                          Tidak ada internet
                        </option>
                      ) : (
                        <>
                          <option value="No">Tidak</option>
                          <option value="Yes">Ya</option>
                        </>
                      )}
                    </select>
                  </div>

                  <div className="field">
                    <label htmlFor="phone">Layanan telepon</label>
                    <select
                      id="phone"
                      value={form.PhoneService}
                      onChange={(e) =>
                        updateField(
                          "PhoneService",
                          e.target.value as CustomerInput["PhoneService"]
                        )
                      }
                    >
                      <option value="Yes">Ya</option>
                      <option value="No">Tidak</option>
                    </select>
                  </div>

                  <div className="field">
                    <label htmlFor="lines">Saluran telepon ganda</label>
                    <select
                      id="lines"
                      disabled={form.PhoneService === "No"}
                      value={form.MultipleLines}
                      onChange={(e) =>
                        updateField(
                          "MultipleLines",
                          e.target.value as CustomerInput["MultipleLines"]
                        )
                      }
                    >
                      {form.PhoneService === "No" ? (
                        <option value="No phone service">Tanpa telepon</option>
                      ) : (
                        <>
                          <option value="No">Tidak</option>
                          <option value="Yes">Ya</option>
                        </>
                      )}
                    </select>
                  </div>

                  <div className="field">
                    <label htmlFor="gender">Jenis kelamin</label>
                    <select
                      id="gender"
                      value={form.gender}
                      onChange={(e) =>
                        updateField(
                          "gender",
                          e.target.value as CustomerInput["gender"]
                        )
                      }
                    >
                      <option value="Female">Perempuan</option>
                      <option value="Male">Laki-laki</option>
                    </select>
                  </div>

                  <div className="field">
                    <label htmlFor="senior">Lansia (Senior citizen)</label>
                    <select
                      id="senior"
                      value={form.SeniorCitizen}
                      onChange={(e) =>
                        updateField(
                          "SeniorCitizen",
                          e.target.value as CustomerInput["SeniorCitizen"]
                        )
                      }
                    >
                      <option value="No">Tidak</option>
                      <option value="Yes">Ya</option>
                    </select>
                  </div>

                  <div className="field">
                    <label htmlFor="partner">Memiliki pasangan</label>
                    <select
                      id="partner"
                      value={form.Partner}
                      onChange={(e) =>
                        updateField(
                          "Partner",
                          e.target.value as CustomerInput["Partner"]
                        )
                      }
                    >
                      <option value="No">Tidak</option>
                      <option value="Yes">Ya</option>
                    </select>
                  </div>

                  <div className="field">
                    <label htmlFor="dependents">Memiliki tanggungan</label>
                    <select
                      id="dependents"
                      value={form.Dependents}
                      onChange={(e) =>
                        updateField(
                          "Dependents",
                          e.target.value as CustomerInput["Dependents"]
                        )
                      }
                    >
                      <option value="No">Tidak</option>
                      <option value="Yes">Ya</option>
                    </select>
                  </div>
                </div>
              )}
            </div>

            <button type="submit" className="primary-btn" disabled={loading}>
              {loading
                ? "Memverifikasi ke server..."
                : "Verifikasi Prediksi via API"}
            </button>
          </form>

          <aside
            id="hasil-prediksi"
            ref={resultRef}
            className="panel result-sticky"
            aria-live="polite"
          >
            <div className={`result-accent-bar ${riskClass}`} />
            <div className="result-body">
              <div className="result-top-row">
                <h2 className="section-heading">Hasil prediksi risiko</h2>
                <span className="sync-tag">
                  {loading
                    ? "Sinkron API..."
                    : syncMode === "api"
                    ? "Terverifikasi API"
                    : "Pratinjau langsung"}
                </span>
              </div>

              {error && <div className="error-box">{error}</div>}

              <div className="risk-header">
                <div className={`risk-percent ${riskClass}`}>
                  {result.percent.toFixed(1)}%
                </div>
                <span className={`risk-badge risk-${riskClass}`}>
                  Risiko {result.riskLevel}
                </span>
              </div>

              <div className="meter-wrap">
                <div className="meter-track">
                  <div className="meter-clip">
                    <div
                      className={`meter-fill ${riskClass}`}
                      style={{
                        transform: `scaleX(${Math.min(
                          1,
                          Math.max(0.02, result.probability)
                        )})`,
                      }}
                    />
                  </div>
                  <div
                    className="meter-threshold-pin"
                    style={{ left: `${thresholdPct}%` }}
                    title={`Batas alarm model: ${thresholdPct}%`}
                  />
                </div>
                <div className="meter-scale">
                  <span>0% Aman</span>
                  <span>
                    Batas alarm <strong>{thresholdPct}%</strong>
                  </span>
                  <span>100% Cabut</span>
                </div>
              </div>

              <div className={`decision-summary ${riskClass}`}>
                <span className="decision-title">
                  {result.prediction === 1
                    ? "Keputusan: Berisiko cabut (perlu ditindaklanjuti)"
                    : "Keputusan: Diprediksi bertahan"}
                </span>
                <span>{result.recommendation}</span>
              </div>

              <h3 className="section-heading">Faktor pemicu pelanggan ini</h3>
              <ul className="factor-list">
                {result.factors.map((f) => (
                  <li key={f.label} className={`factor-item ${f.direction}`}>
                    <div className="factor-head">
                      <span className="factor-title">{f.label}</span>
                      <span className={`factor-tag ${f.direction}`}>
                        {f.direction === "risk" ? "Pemicu" : "Pelindung"}
                      </span>
                    </div>
                    <span className="factor-detail">{f.detail}</span>
                  </li>
                ))}
              </ul>
            </div>
          </aside>
        </section>

        <section
          className="model-section"
          id="evaluasi-model"
          aria-label="Transparansi model"
        >
          <div className="model-grid">
            <div>
              <h2 className="section-heading">Evaluasi nyata pada data uji</h2>
              <p className="field-hint">
                Model <strong>{MODEL_INFO.name}</strong> ({MODEL_INFO.treeCount}{" "}
                pohon keputusan) dilatih pada 5.634 pelanggan dan diuji pada 1.409
                pelanggan dataset IBM Telco Customer Churn dengan threshold optimal{" "}
                {MODEL_INFO.threshold.toFixed(2)}.
              </p>

              <div className="metrics-grid">
                <div className="metric-cell">
                  <div className="metric-val">
                    {MODEL_INFO.metrics.test_roc_auc.toFixed(3)}
                  </div>
                  <div className="metric-label">ROC-AUC (Test Set)</div>
                </div>
                <div className="metric-cell">
                  <div className="metric-val">
                    {(MODEL_INFO.metrics.test_recall * 100).toFixed(1)}%
                  </div>
                  <div className="metric-label">Recall kelas cabut</div>
                </div>
                <div className="metric-cell">
                  <div className="metric-val">
                    {MODEL_INFO.metrics.test_f1.toFixed(3)}
                  </div>
                  <div className="metric-label">F1-Score (th 0,33)</div>
                </div>
                <div className="metric-cell">
                  <div className="metric-val">
                    {(MODEL_INFO.metrics.test_accuracy * 100).toFixed(1)}%
                  </div>
                  <div className="metric-label">Akurasi keseluruhan</div>
                </div>
              </div>

              <div className="cm-card">
                <h3 className="cm-title">
                  Ringkasan Confusion Matrix (1.409 data uji, threshold 0,33)
                </h3>
                <div className="cm-grid">
                  <div className="cm-cell good">
                    <div className="cm-num">270</div>
                    <div className="cm-desc">True Positive (cabut terdeteksi)</div>
                  </div>
                  <div className="cm-cell warn">
                    <div className="cm-num">104</div>
                    <div className="cm-desc">False Negative (cabut lolos)</div>
                  </div>
                  <div className="cm-cell warn">
                    <div className="cm-num">220</div>
                    <div className="cm-desc">False Positive (alarm promo)</div>
                  </div>
                  <div className="cm-cell good">
                    <div className="cm-num">815</div>
                    <div className="cm-desc">True Negative (aman bertahan)</div>
                  </div>
                </div>
              </div>
            </div>

            <div>
              <h2 className="section-heading">
                Fitur paling berpengaruh di model
              </h2>
              <p className="field-hint">
                Bobot kepentingan fitur dari Gradient Boosting yang terlatih.
              </p>
              <div className="imp-list">
                {MODEL_INFO.topFeatures.slice(0, 6).map((item) => {
                  const pct = item.importance * 100;
                  const maxImp = MODEL_INFO.topFeatures[0].importance;
                  const rel = Math.max(4, (item.importance / maxImp) * 100);
                  return (
                    <div key={item.feature} className="imp-row">
                      <div className="imp-head">
                        <span>{FEATURE_LABELS[item.feature] ?? item.feature}</span>
                        <span className="imp-pct">{pct.toFixed(1)}%</span>
                      </div>
                      <div className="imp-bar-track">
                        <div
                          className="imp-bar-fill"
                          style={{ width: `${rel}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>

          <details className="figures-details">
            <summary className="figures-summary">
              <span>Lihat 6 grafik hasil EDA &amp; evaluasi eksperimen</span>
              <span className="field-hint">Klik untuk buka/tutup</span>
            </summary>
            <div className="figures-grid">
              {EXPERIMENT_FIGURES.map((fig) => (
                <figure key={fig.src} className="figure-card">
                  <img src={fig.src} alt={fig.caption} loading="lazy" />
                  <figcaption>{fig.caption}</figcaption>
                </figure>
              ))}
            </div>
          </details>
        </section>
      </main>

      {/* Sticky mobile bottom bar so users always see live risk without scrolling */}
      <div className="mobile-dock" role="region" aria-label="Ringkasan risiko cepat">
        <div className="dock-info">
          <span className={`dock-percent ${riskClass}`}>
            {result.percent.toFixed(1)}%
          </span>
          <div className="dock-meta">
            <span className="dock-label">Peluang Churn</span>
            <span className="dock-status">
              Risiko {result.riskLevel} ·{" "}
              {result.prediction === 1 ? "Perlu retensi" : "Aman"}
            </span>
          </div>
        </div>
        <button type="button" className="dock-btn" onClick={scrollToResult}>
          Lihat Detail
        </button>
      </div>

      <footer className="site-footer">
        <div className="container">
          Prototipe UAS Machine Learning — Prediksi Customer Churn Telekomunikasi
          (IBM Telco Customer Churn, 7.043 data). Inferensi berjalan langsung dari
          model Gradient Boosting yang diekspor tanpa mengubah bobot (paritas
          numerik 0,00000000).
        </div>
      </footer>
    </>
  );
}
