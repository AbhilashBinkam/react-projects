import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import LinearRegressionPOC from './linear_regression_poc.jsx'

createRoot(document.getElementById('root')).render(
  <StrictMode>
    <LinearRegressionPOC />
  </StrictMode>,
)
