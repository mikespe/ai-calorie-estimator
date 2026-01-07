import CalorieEstimator from './components/CalorieEstimator'

function App() {
  return (
    <div className="min-h-screen bg-gray-100">
      <div className="container mx-auto py-8 px-4">
        <h1 className="text-3xl font-bold text-center text-gray-800 mb-8">
          Calorie Estimator
        </h1>
        <CalorieEstimator />
      </div>
    </div>
  )
}

export default App
