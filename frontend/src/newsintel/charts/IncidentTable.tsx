import type { NewsEvent } from "../types";

interface Props {
  events: NewsEvent[];
  showType?: boolean;
}

const TYPE_BADGE: Record<string, string> = {
  accident:    "bg-amber-100 text-amber-700 dark:bg-amber-900/30 dark:text-amber-400",
  crime:       "bg-red-100 text-red-700 dark:bg-red-900/30 dark:text-red-400",
  disaster:    "bg-blue-100 text-blue-700 dark:bg-blue-900/30 dark:text-blue-400",
  crop_report: "bg-green-100 text-green-700 dark:bg-green-900/30 dark:text-green-400",
  unknown:     "bg-gray-100 text-gray-600 dark:bg-gray-700 dark:text-gray-400",
};

export default function IncidentTable({ events, showType = false }: Props) {
  const rows = events.slice(0, 50);

  return (
    <div className="rounded-2xl border border-gray-200 bg-white dark:border-gray-700 dark:bg-gray-800">
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-gray-100 dark:border-gray-700">
              {showType && (
                <th className="px-5 py-3 text-left text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
                  Type
                </th>
              )}
              <th className="px-5 py-3 text-left text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
                Date
              </th>
              <th className="px-5 py-3 text-left text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
                Subtype
              </th>
              <th className="px-5 py-3 text-left text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
                District
              </th>
              <th className="px-5 py-3 text-left text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
                Division
              </th>
              <th className="px-5 py-3 text-left text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
                Summary
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-gray-50 dark:divide-gray-700">
            {rows.map((e) => (
              <tr
                key={e.incident_id}
                className="hover:bg-gray-50 dark:hover:bg-gray-700/40"
              >
                {showType && (
                  <td className="px-5 py-3">
                    <span
                      className={`inline-flex rounded-full px-2.5 py-0.5 text-xs font-medium capitalize ${TYPE_BADGE[e.event_type] ?? TYPE_BADGE.unknown}`}
                    >
                      {e.event_type.replace("_", " ")}
                    </span>
                  </td>
                )}
                <td className="whitespace-nowrap px-5 py-3 text-gray-600 dark:text-gray-300">
                  {e.canonical_date?.slice(0, 10) ?? "—"}
                </td>
                <td className="px-5 py-3 text-gray-600 capitalize dark:text-gray-300">
                  {(e.subtype || "—").replace("_", " ")}
                </td>
                <td className="px-5 py-3 text-gray-600 dark:text-gray-300">
                  {e.district || "—"}
                </td>
                <td className="px-5 py-3 text-gray-600 dark:text-gray-300">
                  {(e.division || "—").replace(" Division", "")}
                </td>
                <td className="max-w-xs truncate px-5 py-3 text-gray-500 dark:text-gray-400">
                  {e.summary || "—"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {events.length > 50 && (
        <div className="border-t border-gray-100 px-5 py-3 text-xs text-gray-400 dark:border-gray-700 dark:text-gray-500">
          Showing 50 of {events.length} incidents
        </div>
      )}
    </div>
  );
}
