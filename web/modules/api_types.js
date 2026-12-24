/** Live UI limits shared with Python, and the release-version carrier kept at this path for older updaters. */
export const MAX_LINK_ACTIONS = 12;
export const MAX_QUIZ_OPTIONS = 6;
// Mirror task_decision._COMMENT_MAX: ingress refuses longer comments, never
// truncates; cards must offer only comments the ingress can deliver verbatim.
export const MAX_DECISION_COMMENT = 2000;
export const GATEWAY_CONTRACT_VERSION = '7.14.8-alpha.0';
