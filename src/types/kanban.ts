// Shared Linear / kanban DTOs. Deliberately pure: no Node or server imports.

export type LinearTeam = { id: string; key: string; name: string };
export type KanbanState = {
  id: string;
  name: string;
  color: string;
  position: number;
  type: string;
};
export type KanbanLabel = { id: string; name: string; color: string };
export type LinearMember = { id: string; displayName: string };
export type KanbanIssue = {
  id: string;
  identifier: string;
  title: string;
  priority: number;
  url: string;
  stateId: string;
  createdAt: string;
  updatedAt: string;
  project?: string;
  projectId?: string;
  assignee?: string;
  assigneeId?: string;
  labels: KanbanLabel[];
  subIssue?: { total: number; done: number };
};
export type KanbanBoard = { states: KanbanState[]; issues: KanbanIssue[] };

export type SubIssue = { identifier: string; title: string; stateName: string; stateType: string; assignee?: string };
export type IssueComment = { id: string; author: string; body: string; createdAt: string; pending?: boolean };
export type IssueAttachment = { id: string; title: string; url: string };
export type IssueParentLink = { id: string; identifier: string; title: string; url: string };
export type IssueDetail = {
  description: string;
  subIssue: { total: number; done: number };
  children: SubIssue[];
  comments: IssueComment[];
  attachments: IssueAttachment[];
  parent?: IssueParentLink;
  commentsTruncated: boolean;
  childrenTruncated: boolean;
  commentsIncomplete: boolean;
  childrenIncomplete: boolean;
  issue: KanbanIssue;
  teamId: string;
  states: KanbanState[];
};
