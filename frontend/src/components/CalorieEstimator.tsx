import { useState, useCallback } from 'react'
import ImageUpload from './ImageUpload'
import CalorieResult from './CalorieResult'
import { useCalorieEstimate } from '../hooks/useCalorieEstimate'

export default function CalorieEstimator() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const { estimateCalories, result, isLoading, error, reset } = useCalorieEstimate()

  const handleImageSelect = useCallback((file: File) => {
    setSelectedFile(file)
    setPreview(URL.createObjectURL(file))
    reset()
  }, [reset])

  const handleSubmit = async () => {
    if (selectedFile) {
      await estimateCalories(selectedFile)
    }
  }

  const handleReset = () => {
    setSelectedFile(null)
    setPreview(null)
    reset()
  }

  return (
    <div className="max-w-xl mx-auto space-y-6">
      <div className="bg-white rounded-lg shadow-md p-6">
        <ImageUpload
          onImageSelect={handleImageSelect}
          preview={preview}
          disabled={isLoading}
        />

        <div className="mt-6 flex gap-4">
          <button
            onClick={handleSubmit}
            disabled={!selectedFile || isLoading}
            className={`
              flex-1 py-3 px-4 rounded-lg font-medium text-white
              transition-colors duration-200
              ${
                !selectedFile || isLoading
                  ? 'bg-gray-300 cursor-not-allowed'
                  : 'bg-blue-500 hover:bg-blue-600'
              }
            `}
          >
            {isLoading ? 'Analyzing...' : 'Estimate Calories'}
          </button>

          {(selectedFile || result) && (
            <button
              onClick={handleReset}
              disabled={isLoading}
              className="py-3 px-4 rounded-lg font-medium text-gray-600 bg-gray-100 hover:bg-gray-200 transition-colors duration-200"
            >
              Reset
            </button>
          )}
        </div>
      </div>

      <CalorieResult
        calories={result?.estimated_calories || 0}
        isLoading={isLoading}
        error={error}
      />

      {result && !isLoading && (
        <div className="text-center text-sm text-gray-400">
          <p>Note: This is an AI estimate and may not be accurate.</p>
          <p>Use as a reference only.</p>
        </div>
      )}
    </div>
  )
}
