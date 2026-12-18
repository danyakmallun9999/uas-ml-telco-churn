"use client";

import { useState, useEffect, useCallback } from "react";
import {
  CustomerInput,
  MODEL_INFO,
  PredictionResult,
  predictChurn,
} from "@/lib/predict";

const PRESETS: Record<string, { label: string; data: CustomerInput }> = {
  highRisk: {
    label: "Pelanggan baru rawan cabut",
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
    label: "Kontrak bulanan DSL",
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
    label: "Pelanggan setia kontrak 2 tahun",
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

export default function HomePage() {
  const [form, setForm] = useState<CustomerInput>(PRESETS.highRisk.data);
  const [result, setResult] = useState<PredictionResult>(() =>
    predictChurn(PRESETS.highRisk.data)
  );
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runPrediction = useCallback(async (payload: CustomerInput) => {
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
        setError(data.error || "Gagal menghitung prediksi.");
      } else {
        setResult(data as PredictionResult);
      }
    } catch {
      setError("Koneksi ke API gagal; menampilkan hasil hitung lokal.");
      setResult(predictChurn(payload));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void runPrediction(PRESETS.highRisk.data);
  }, [runPrediction]);

  function updateField<K extends keyof CustomerInput>(
    key: K,
    value: CustomerInput[K]
  ) {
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
      } else if (key === "InternetService" && prev.InternetService === "No" && value !== "No") {
        next.OnlineSecurity = "No";
        next.OnlineBackup = "No";
        next.DeviceProtection = "No";
        next.TechSupport = "No";
        next.StreamingTV = "No";
        next.StreamingMovies = "No";
      }
      if (key === "PhoneService" && value === "No") {
        next.MultipleLines = "No phone service";
      } else if (key === "PhoneService" && value === "Yes" && prev.MultipleLines === "No phone service") {
        next.MultipleLines = "No";
      }
      return next;
    });
  }

  function applyPreset(key: string) {
    const preset = PRESETS[key];
    if (!preset) return;
    setForm(preset.data);
    void runPrediction(preset.data);
  }

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    void runPrediction(form);
  }

  const riskClass =
    result.riskLevel === "Tinggi"
      ? "high"
      : result.riskLevel === "Sedang"
      ? "med"
      : "low";

  const hasInternet = form.InternetService !== "No";

  return (
    <>
      <header className="site-header">
        <div className="container header-inner">
          <div className="brand">Telco Churn Predictor</div>
          <div className="header-note">
            Proyek UAS Machine Learning (Model: {MODEL_INFO.name})
          </div>
        </div>
      </header>

      <main className="container">
        <section className="hero">
          <h1>Cek risiko pelanggan berhenti langganan</h1>
          <p>
            Masukkan profil pelanggan telekomunikasi untuk menghitung peluang
            berhenti langganan (churn) beserta faktor pemicu dan saran retensi.
          </p>

          <div className="preset-row">
            <span className="preset-label">Coba cepat:</span>
            {Object.entries(PRESETS).map(([key, item]) => (
              <button
                key={key}
                type="button"
                className="preset-btn"
                onClick={() => applyPreset(key)}
              >
                {item.label}
              </button>
            ))}
          </div>
        </section>

        <section className="workbench" aria-label="Formulir dan hasil prediksi">
          <form className="panel" onSubmit={handleSubmit}>
            <div className="form-group-block">
              <h2 className="section-heading">1. Kontrak dan tagihan</h2>
              <div className="field-grid">
                <div className="field">
                  <label htmlFor="contract">Jenis kontrak</label>
                  <select
                    id="contract"
                    value={form.Contract}
                    onChange={(e) =>
                      updateField(
                        "Contract",
                        e.target.value as CustomerInput["Contract"]
                      )
                    }
                  >
                    <option value="Month-to-month">Bulanan (Month-to-month)</option>
                    <option value="One year">1 Tahun (One year)</option>
                    <option value="Two year">2 Tahun (Two year)</option>
                  </select>
                </div>

                <div className="field">
                  <label htmlFor="tenure">Lama langganan (bulan)</label>
                  <input
                    id="tenure"
                    type="number"
                    min={0}
                    max={72}
                    value={form.tenure}
                    onChange={(e) => updateField("tenure", Number(e.target.value))}
                  />
                </div>

                <div className="field">
                  <label htmlFor="monthly">Tagihan bulanan (USD)</label>
                  <input
                    id="monthly"
                    type="number"
                    min={18}
                    max={150}
                    step="0.5"
                    value={form.MonthlyCharges}
                    onChange={(e) =>
                      updateField("MonthlyCharges", Number(e.target.value))
                    }
                  />
                </div>

                <div className="field">
                  <label htmlFor="total">Total tagihan (USD)</label>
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
                  <span className="field-hint">
                    Otomatis diperbarui dari lama x tagihan bulanan
                  </span>
                </div>
              </div>
            </div>

            <div className="form-group-block">
              <h2 className="section-heading">2. Layanan internet dan proteksi</h2>
              <div className="field-grid">
                <div className="field">
                  <label htmlFor="internet">Layanan internet</label>
                  <select
                    id="internet"
                    value={form.InternetService}
                    onChange={(e) =>
                      updateField(
                        "InternetService",
                        e.target.value as CustomerInput["InternetService"]
                      )
                    }
                  >
                    <option value="Fiber optic">Fiber optic</option>
                    <option value="DSL">DSL</option>
                    <option value="No">Tidak pakai internet</option>
                  </select>
                </div>

                <div className="field">
                  <label htmlFor="security">Keamanan online</label>
                  <select
                    id="security"
                    disabled={!hasInternet}
                    value={form.OnlineSecurity}
                    onChange={(e) =>
                      updateField(
                        "OnlineSecurity",
                        e.target.value as CustomerInput["OnlineSecurity"]
                      )
                    }
                  >
                    {!hasInternet ? (
                      <option value="No internet service">Tidak ada internet</option>
                    ) : (
                      <>
                        <option value="No">Tidak</option>
                        <option value="Yes">Ya</option>
                      </>
                    )}
                  </select>
                </div>

                <div className="field">
                  <label htmlFor="tech">Dukungan teknis</label>
                  <select
                    id="tech"
                    disabled={!hasInternet}
                    value={form.TechSupport}
                    onChange={(e) =>
                      updateField(
                        "TechSupport",
                        e.target.value as CustomerInput["TechSupport"]
                      )
                    }
                  >
                    {!hasInternet ? (
                      <option value="No internet service">Tidak ada internet</option>
                    ) : (
                      <>
                        <option value="No">Tidak</option>
                        <option value="Yes">Ya</option>
                      </>
                    )}
                  </select>
                </div>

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
                      <option value="No internet service">Tidak ada internet</option>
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
                      <option value="No internet service">Tidak ada internet</option>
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
                      <option value="No internet service">Tidak ada internet</option>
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
                      <option value="No internet service">Tidak ada internet</option>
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
              </div>
            </div>

            <div className="form-group-block">
              <h2 className="section-heading">3. Pembayaran dan profil</h2>
              <div className="field-grid">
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
                  <label htmlFor="paperless">Tagihan digital (paperless)</label>
                  <select
                    id="paperless"
                    value={form.PaperlessBilling}
                    onChange={(e) =>
                      updateField(
                        "PaperlessBilling",
                        e.target.value as CustomerInput["PaperlessBilling"]
                      )
                    }
                  >
                    <option value="Yes">Ya</option>
                    <option value="No">Tidak</option>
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
              </div>
            </div>

            <button type="submit" className="primary-btn" disabled={loading}>
              {loading ? "Menghitung risiko..." : "Hitung risiko churn"}
            </button>
          </form>

          <aside className="panel result-sticky" aria-live="polite">
            <h2 className="section-heading">Hasil prediksi</h2>

            {error && <div className="error-box">{error}</div>}

            <div className="risk-header">
              <div className="risk-percent">{result.percent.toFixed(1)}%</div>
              <span className={`risk-badge risk-${riskClass}`}>
                Risiko {result.riskLevel}
              </span>
            </div>

            <div className="meter-wrap">
              <div className="meter-track">
                <div
                  className={`meter-fill ${riskClass}`}
                  style={{ transform: `scaleX(${Math.min(1, Math.max(0.02, result.probability))})` }}
                />
              </div>
              <div className="meter-scale">
                <span>0% Aman</span>
                <span>Batas alarm {Math.round(result.threshold * 100)}%</span>
                <span>100% Cabut</span>
              </div>
            </div>

            <p className="decision-summary">
              <strong>Keputusan model:</strong>{" "}
              {result.prediction === 1
                ? "Berisiko cabut (perlu ditindaklanjuti)."
                : "Diprediksi bertahan."}
              <br />
              <span>{result.recommendation}</span>
            </p>

            <h3 className="section-heading">Faktor utama pelanggan ini</h3>
            <ul className="factor-list">
              {result.factors.map((f) => (
                <li key={f.label} className={`factor-item ${f.direction}`}>
                  <span className="factor-title">{f.label}</span>
                  <span className="factor-detail">{f.detail}</span>
                </li>
              ))}
            </ul>
          </aside>
        </section>

        <section className="model-section" aria-label="Transparansi model">
          <div className="model-grid">
            <div>
              <h2 className="section-heading">Evaluasi nyata pada data uji</h2>
              <p className="field-hint">
                Model {MODEL_INFO.name} ({MODEL_INFO.treeCount} pohon keputusan)
                dilatih pada 5.634 pelanggan dan diuji pada 1.409 pelanggan
                dataset IBM Telco Customer Churn dengan threshold optimal{" "}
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
                        <span>{pct.toFixed(1)}%</span>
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
        </section>
      </main>

      <footer className="site-footer">
        <div className="container">
          Prototipe UAS Machine Learning — Prediksi Customer Churn Telekomunikasi
          (IBM Telco Customer Churn, 7.043 data). Inferensi berjalan langsung dari
          model Gradient Boosting yang diekspor tanpa mengubah bobot.
        </div>
      </footer>
    </>
  );
}
