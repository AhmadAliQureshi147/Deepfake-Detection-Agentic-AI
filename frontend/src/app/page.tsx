import { UploadWorkspace } from "@/components/UploadWorkspace";

export default function HomePage() {
  return (
    <main className="mx-auto flex min-h-screen max-w-5xl flex-col gap-10 px-4 py-10 md:px-8">
      <UploadWorkspace />
    </main>
  );
}
