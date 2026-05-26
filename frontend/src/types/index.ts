// ── Articles ─────────────────────────────────────────────────────────────────

export type ArticlePipelineStatus = 'unprocessed' | 'filtered' | 'no_event' | 'done' | 'error'

export interface ArticleListItem {
  id: number
  external_id: string | null
  title: string | null
  source: string | null
  language: string | null
  published_at: string | null
  word_count: number | null
  created_at: string
  pipeline_status: ArticlePipelineStatus
  pipeline_stage: string | null
  events_count: number
}

export interface ArticleListResponse {
  items: ArticleListItem[]
  total: number
  page: number
  limit: number
  pages: number
}

export interface PipelineLogDetail {
  status: string
  last_stage: string | null
  prefilter_types: string[]
  pass1_event_types: string[]
  events_saved: number
  error_message: string | null
  processing_ms: number | null
  updated_at: string
}

export interface EventEntityDetail {
  id: number
  entity_type: string
  entity_name: string
  normalized_name: string | null
  role: string | null
  confidence: string | null
}

export interface EventEvidenceDetail {
  id: number
  field_name: string | null
  extracted_value: string | null
  evidence_sentence: string | null
  confidence: string | null
}

export interface EventDetail {
  id: number
  event_type: string
  event_subtype: string | null
  event_date: string | null
  event_date_confidence: string | null
  country: string | null
  division: string | null
  district: string | null
  upazila: string | null
  location_text: string | null
  latitude: string | null
  longitude: string | null
  death_count: number | null
  injury_count: number | null
  affected_count: number | null
  victim_count: number | null
  suspect_count: number | null
  arrest_count: number | null
  vehicle_count: number | null
  money_amount: string | null
  summary: string | null
  confidence: string | null
  extraction_model: string | null
  created_at: string
  entities: EventEntityDetail[]
  evidence: EventEvidenceDetail[]
}

export interface ArticleDetail {
  id: number
  external_id: string | null
  title: string | null
  body: string
  url: string | null
  source: string | null
  source_type: string | null
  language: string | null
  published_at: string | null
  word_count: number | null
  author: string | null
  section: string | null
  tags: string[] | null
  created_at: string
  updated_at: string
  pipeline_log: PipelineLogDetail | null
  events: EventDetail[]
}

export interface NewsEvent {
  incident_id: string
  event_type: 'accident' | 'crime' | 'disaster' | 'crop_report' | 'unknown'
  subtype: string
  canonical_date: string | null
  district: string
  division: string
  country: string
  summary: string
  member_count: number
  top_confidence: number
  latitude: number | null
  longitude: number | null
}

export interface EventMetric {
  incident_id: string
  event_type: string
  metric_name: string
  value: number
  published_at: string | null
}

// Pipeline
export interface LLMModelInfo {
  provider: string
  model: string
  host: string | null
}

export interface PipelineConfig {
  pass1: LLMModelInfo
  pass2: LLMModelInfo
}

export interface PipelineStatus {
  total_articles: number
  articles_with_events: number
  total_events: number
  events_by_type: Record<string, number>
  articles_logged: number
  articles_unqueued: number
  by_pipeline_status: Record<string, number>
}

export interface EnqueueResponse {
  article_id: number
  task_id: string
  message: string
}

export interface BatchEnqueueResponse {
  enqueued: number
  message: string
}

// Audit (same shape as /audit/pipeline endpoint)
export interface FunnelStage {
  stage: string
  label: string
  count: number | null
}

export interface LLMPassStats {
  calls: number
  cost_usd: number
  tokens: number
}

export interface AuditData {
  funnel: FunnelStage[]
  language_breakdown: Record<string, number>
  source_breakdown: Array<{ source: string; count: number }>
  prefilter: {
    input_rows: number
    kept_rows: number
    dropped_rows: number
    kept_by_keyword: number
    kept_by_embedding: number
    kept_by_keyword_only: number
    kept_by_embedding_only: number
    per_type_keyword_hits: Record<string, number>
    per_type_embedding_hits: Record<string, number>
    cosine_threshold: number
    cosine_threshold_bn: number
  }
  pass1: {
    total_classified: number
    no_event: number
    has_event: number
    by_type: Record<string, number>
  }
  pass2: Record<string, number>
  final_by_type: Record<string, number>
  llm_cost: {
    total_calls: number
    total_cost_usd: number
    total_tokens: number
    by_pass: Record<string, LLMPassStats>
  }
}
