import type { ReactNode } from "react";
import { Inter } from "next/font/google";
import { copy } from "@/lib/copy";
import "./globals.css";

const inter = Inter({ subsets: ["latin"], display: "swap" });

/** If the main CSS chunk fails to load, the app still renders on a dark canvas (not unstyled white). */
const criticalCss = `
:root{color-scheme:dark}
html{background-color:#020617}
body{margin:0;min-height:100vh;background-color:#020617;color:#f1f5f9;-webkit-font-smoothing:antialiased;font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
`;

export const metadata = {
  title: copy.meta.title,
  description: copy.meta.subtitle,
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" className="dark">
      <head>
        <style dangerouslySetInnerHTML={{ __html: criticalCss }} />
      </head>
      <body className={`${inter.className} min-h-screen bg-slate-950 text-slate-100 antialiased`}>
        {children}
      </body>
    </html>
  );
}
