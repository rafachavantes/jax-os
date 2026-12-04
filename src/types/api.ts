// Shared API envelope types. Deliberately pure: no runtime imports.

export type Envelope<T> = { ok: true; data: T } | { ok: false; error: string };

export type TtydConfig = {
  configured: boolean;
  reachable: boolean;
  roUrl?: string;
  rwUrl?: string;
};
