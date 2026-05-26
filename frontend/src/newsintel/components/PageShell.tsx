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
    <div className="rounded-2xl border border-red-200 bg-red-50 p-6 text-red-700 dark:border-red-800 dark:bg-red-900/20 dark:text-red-400">
      <p className="font-semibold">Failed to load data</p>
      <p className="mt-1 text-sm">{message}</p>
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
    <div className="mb-6 flex items-center gap-4">
      <div
        className="h-12 w-1 flex-shrink-0 rounded-full"
        style={{ background: color }}
      />
      <div>
        <div className="flex items-center gap-2">
          <span className="text-2xl">{icon}</span>
          <h1 className="text-2xl font-bold text-gray-800 dark:text-white">
            {title}
          </h1>
          <span className="ml-1 rounded-full bg-gray-100 px-2.5 py-0.5 text-xs font-medium text-gray-500 dark:bg-gray-700 dark:text-gray-400">
            {count} incidents
          </span>
        </div>
        <p className="mt-0.5 text-sm text-gray-500 dark:text-gray-400">
          {subtitle}
        </p>
      </div>
    </div>
  );
}
