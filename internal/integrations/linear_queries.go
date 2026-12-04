package integrations

const teamsQuery = `{ teams { nodes { id key name } } }`

const boardQuery = `query Board($teamId: String!) {
  team(id: $teamId) {
    states { nodes { id name color position type } }
    issues(
      first: 250
      orderBy: updatedAt
      filter: {
        parent: { null: true }
        state: { type: { nin: ["canceled", "duplicate", "triage"] } }
        or: [{ completedAt: { null: true } }, { completedAt: { gt: "-P1W" } }]
      }
    ) {
      nodes {
        id identifier title priority url
        createdAt updatedAt
        state { id }
        project { id name }
        assignee { id displayName }
        labels { nodes { id name color } }
        children(first: 50) { nodes { state { type } } }
      }
    }
  }
}`

const countsQuery = `{ issues(first: 250, filter: { state: { type: { in: ["backlog", "unstarted", "started"] } } }) { nodes { project { name } } } }`

const updateMutation = `mutation Update($id: String!, $input: IssueUpdateInput!) {
  issueUpdate(id: $id, input: $input) { success }
}`

const commentMutation = `mutation Comment($issueId: String!, $body: String!) {
  commentCreate(input: { issueId: $issueId, body: $body }) { success }
}`

const issueDetailQuery = `query IssueDetail($id: String!, $commentsCursor: String, $childrenCursor: String) {
  issue(id: $id) {
    id identifier title priority url
    createdAt updatedAt
    state { id }
    project { id name }
    assignee { id displayName }
    labels { nodes { id name color } }
    team { id states { nodes { id name color position type } } }
    description
    attachments { nodes { id title url } }
    parent { id identifier title url }
    children(first: 100, after: $childrenCursor) {
      nodes { identifier title state { name type } assignee { displayName } }
      pageInfo { hasNextPage endCursor }
    }
    comments(first: 100, after: $commentsCursor) {
      nodes { id body createdAt user { displayName } botActor { name } }
      pageInfo { hasNextPage endCursor }
    }
  }
}`

const membersQuery = `query Members($teamId: String!) { team(id: $teamId) { members { nodes { id displayName } } } }`

const labelsQuery = `query Labels($teamId: String!) { team(id: $teamId) { labels { nodes { id name color } } } }`

const issueCreateMutation = `mutation Create($input: IssueCreateInput!) {
  issueCreate(input: $input) { success issue { id identifier } }
}`
