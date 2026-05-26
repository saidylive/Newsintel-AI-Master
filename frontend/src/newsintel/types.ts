export interface NewsEvent {
  incident_id: string;
  event_type: "accident" | "crime" | "disaster" | "crop_report" | "unknown";
  subtype: string;
  canonical_date: string | null;
  district: string;
  division: string;
  country: string;
  summary: string;
  member_count: number;
  top_confidence: number;
  latitude: number | null;
  longitude: number | null;
}

export interface EventMetric {
  incident_id: string;
  event_type: string;
  metric_name: string;
  value: number;
  published_at: string | null;
}
