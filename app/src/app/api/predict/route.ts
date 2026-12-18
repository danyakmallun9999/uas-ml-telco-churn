import { NextResponse } from "next/server";
import { CustomerInput, MODEL_INFO, predictChurn } from "@/lib/predict";

export async function GET() {
  return NextResponse.json({
    status: "ok",
    model: MODEL_INFO,
  });
}

export async function POST(request: Request) {
  try {
    const body = (await request.json()) as Partial<CustomerInput>;

    const tenure = Number(body.tenure ?? 0);
    const monthly = Number(body.MonthlyCharges ?? 0);
    if (Number.isNaN(tenure) || tenure < 0 || tenure > 120) {
      return NextResponse.json(
        { error: "Lama langganan (tenure) harus angka antara 0 sampai 120 bulan." },
        { status: 400 }
      );
    }
    if (Number.isNaN(monthly) || monthly < 0 || monthly > 500) {
      return NextResponse.json(
        { error: "Tagihan bulanan harus angka antara 0 sampai 500 USD." },
        { status: 400 }
      );
    }

    const input: CustomerInput = {
      gender: body.gender === "Female" ? "Female" : "Male",
      SeniorCitizen: body.SeniorCitizen === "Yes" ? "Yes" : "No",
      Partner: body.Partner === "Yes" ? "Yes" : "No",
      Dependents: body.Dependents === "Yes" ? "Yes" : "No",
      tenure,
      PhoneService: body.PhoneService === "No" ? "No" : "Yes",
      MultipleLines: body.MultipleLines ?? "No",
      InternetService: body.InternetService ?? "Fiber optic",
      OnlineSecurity: body.OnlineSecurity ?? "No",
      OnlineBackup: body.OnlineBackup ?? "No",
      DeviceProtection: body.DeviceProtection ?? "No",
      TechSupport: body.TechSupport ?? "No",
      StreamingTV: body.StreamingTV ?? "No",
      StreamingMovies: body.StreamingMovies ?? "No",
      Contract: body.Contract ?? "Month-to-month",
      PaperlessBilling: body.PaperlessBilling === "No" ? "No" : "Yes",
      PaymentMethod: body.PaymentMethod ?? "Electronic check",
      MonthlyCharges: monthly,
      TotalCharges:
        body.TotalCharges === null || body.TotalCharges === undefined
          ? null
          : Number(body.TotalCharges),
    };

    const result = predictChurn(input);
    return NextResponse.json(result);
  } catch {
    return NextResponse.json(
      { error: "Format permintaan tidak valid." },
      { status: 400 }
    );
  }
}
