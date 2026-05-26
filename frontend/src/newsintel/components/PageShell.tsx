interface SpinnerProps { color?: string }
interface ErrorBoxProps { message: string }
interface DashboardHeaderProps {
  icon: string;
  title: string;
  subtitle: string;
  count: number;
  color: string;
}

export function Spinner({ color = "#465FFF" }: SpinnerProps) {
  return (
    <div className="flex h-64 items-center justify-center">
      <div className="text-center">
        <div
          className="mx-auto mb-3 h-8 w-8 animate-spin rounded-full border-2 border-t-transparent"
          style={{ borderColor: `${color} transparent transparent transparent` }}
        />
        <p className="text-sm text-gray-400">Loading staging data…</p>
      </div>
    </div>
  );
}

export function ErrorBox({ message }: ErrorBoxProps) {
  return (
    <div className="rounded-xl border border-red-200 bg-red-50 p-5 text-red-700">
      <p className="font-semibold text-sm">Failed to load data</p>
      <p className="mt-1 text-xs text-red-500">{message}</p>
      <p className="mt-2 text-xs text-red-400">
        Make sure the backend is running at localhost:8000
      </p>
    </div>
  );
}

export function DashboardHeader({
  icon,
  title,
  subtitle,
  count,
  color,
}: DashboardHeaderProps) {
  return (
    <div className="mb-6 flex items-center justify-between">
      <div className="flex items-center gap-3">
        <div
          className="flex h-10 w-10 items-center justify-center rounded-xl text-xl shadow-sm"
          style={{ background: `${color}18` }}
        >
          {icon}
        </div>
        <div>
          <h2 className="text-lg font-semibold text-gray-800">{title}</h2>
          <p className="text-xs text-gray-400">{subtitle}</p>
        </div>
      </div>
      <span
        className="rounded-lg px-3 py-1.5 text-xs font-semibold"
        style={{ background: `${color}15`, color }}
      >
        {count.toLocaleString()} incidents
      </span>
    </div>
  );
}
