interface CalorieResultProps {
  calories: number
  isLoading: boolean
  error: string | null
}

export default function CalorieResult({ calories, isLoading, error }: CalorieResultProps) {
  if (isLoading) {
    return (
      <div className="bg-white rounded-lg shadow-md p-6 text-center">
        <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-blue-500 mx-auto"></div>
        <p className="mt-4 text-gray-600">Analyzing your meal...</p>
        <p className="text-sm text-gray-400 mt-1">This may take a moment</p>
      </div>
    )
  }

  if (error) {
    return (
      <div className="bg-red-50 border border-red-200 rounded-lg p-6 text-center">
        <svg
          className="mx-auto h-12 w-12 text-red-400"
          fill="none"
          viewBox="0 0 24 24"
          stroke="currentColor"
        >
          <path
            strokeLinecap="round"
            strokeLinejoin="round"
            strokeWidth={2}
            d="M12 8v4m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"
          />
        </svg>
        <p className="mt-4 text-red-600 font-medium">Error</p>
        <p className="text-red-500 text-sm">{error}</p>
      </div>
    )
  }

  if (calories > 0) {
    return (
      <div className="bg-white rounded-lg shadow-md p-6 text-center">
        <p className="text-gray-500 text-sm uppercase tracking-wide">Estimated Calories</p>
        <p className="text-5xl font-bold text-blue-600 mt-2">{calories}</p>
        <p className="text-gray-400 mt-1">kcal</p>
      </div>
    )
  }

  return null
}
