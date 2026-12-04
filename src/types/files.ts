// Shared file-browser DTOs. Deliberately pure: no Node or server imports.

export type Root = "repos" | "vault";

export type FileGitStatus = "added" | "modified" | "deleted" | "untracked";

export type Entry = { name: string; isDir: boolean; mtime: string; size?: number; gitStatus: FileGitStatus | null };
export type DirListing = { dirs: Entry[]; files: Entry[] };
export type FileRead =
  | { binary: false; content: string; hash: string; size: number }
  | { binary: true; content: null; hash: string; size: number };

export type SearchHit = { root: Root; rel: string; name: string };
export type SearchResult = { hits: SearchHit[]; truncated: boolean };

export type RepoRef = { kind: "repo"; name: string } | { kind: "vault" };
export type SearchScope = RepoRef | { kind: "all" };
export type GatedSearchScope = SearchScope | { kind: "reposOnly" };

export type ContentHit = { root: Root; rel: string; line: number; snippet: string };
export type ContentSearchResult = { hits: ContentHit[]; truncated: boolean };
