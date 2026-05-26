interface StatCardProps {
  title: string;
  value: number;
  color: string;
  icon: string;
}

export default function StatCard({ title, value, color, icon }: StatCardProps) {
  return (
    <div className="rounded-2xl border border-gray-200 bg-white p-5 dark:border-gray-700 dark:bg-gray-800">
      <div className="flex items-center justify-between">
        <div>
          <span className="text-sm font-medium text-gray-500 dark:text-gray-400">
            {title}
          </span>
          <h4 className="mt-2 text-2xl font-bold text-gray-800 dark:text-white">
            {value.toLocaleString()}
          </h4>
        </div>
        <div
          className="flex h-12 w-12 items-center justify-center rounded-full text-xl"
          style={{ backgroundColor: `${color}20` }}
        >
          {icon}
        </div>
      </div>
    </div>
  );
}
