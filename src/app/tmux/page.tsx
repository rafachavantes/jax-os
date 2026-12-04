"use client";

import { Suspense } from "react";
import { SessionsPageInner } from "@/features/tmux/TmuxPageContent";

export * from "@/features/tmux/targetValidation";

export default function SessionsPage() {
  return (
    <Suspense>
      <SessionsPageInner />
    </Suspense>
  );
}
