import type { Metadata } from "next";
import { Plus_Jakarta_Sans } from "next/font/google";
import "./globals.css";

const plusJakarta = Plus_Jakarta_Sans({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
  display: "swap",
});

export const metadata: Metadata = {
  title: "Prediksi Customer Churn Telekomunikasi — UAS Machine Learning",
  description:
    "Prototipe aplikasi prediksi risiko pelanggan berhenti langganan berbasis Gradient Boosting (IBM Telco Customer Churn).",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="id" className={plusJakarta.className}>
      <body>{children}</body>
    </html>
  );
}
