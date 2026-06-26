import { Suspense } from "react";
import { ResultsClient } from "@/components/ResultsClient";

function ResultsFallback() {
  return (
    <div className="flex min-h-[40vh] items-center justify-center text-sm text-slate-500">
      Loading report…
    </div>
  );
}

export default function ResultsPage() {
  return (
    <main className="mx-auto flex min-h-screen max-w-5xl flex-col gap-10 px-4 py-10 md:px-8">
      <Suspense fallback={<ResultsFallback />}>
        <ResultsClient />
      </Suspense>
    </main>
  );
}
