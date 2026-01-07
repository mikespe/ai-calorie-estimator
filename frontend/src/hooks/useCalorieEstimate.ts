import { useState } from 'react'
import axios from 'axios'

interface CalorieResult {
  estimated_calories: number
  raw_response: string
}

interface UseCalorieEstimateReturn {
  estimateCalories: (file: File) => Promise<void>
  result: CalorieResult | null
  isLoading: boolean
  error: string | null
  reset: () => void
}

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000'

export function useCalorieEstimate(): UseCalorieEstimateReturn {
  const [result, setResult] = useState<CalorieResult | null>(null)
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const estimateCalories = async (file: File) => {
    setIsLoading(true)
    setError(null)
    setResult(null)

    const formData = new FormData()
    formData.append('file', file)

    try {
      const response = await axios.post<CalorieResult>(
        `${API_URL}/estimate_calories`,
        formData,
        {
          headers: {
            'Content-Type': 'multipart/form-data',
          },
        }
      )
      setResult(response.data)
    } catch (err) {
      if (axios.isAxiosError(err)) {
        setError(err.response?.data?.detail || err.message || 'Failed to estimate calories')
      } else {
        setError('An unexpected error occurred')
      }
    } finally {
      setIsLoading(false)
    }
  }

  const reset = () => {
    setResult(null)
    setError(null)
    setIsLoading(false)
  }

  return { estimateCalories, result, isLoading, error, reset }
}
