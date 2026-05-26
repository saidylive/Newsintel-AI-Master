import { Routes, Route, Navigate } from 'react-router-dom'
import Layout from './components/Layout'
import Overview from './pages/Overview'
import AccidentDashboard from './pages/AccidentDashboard'
import CrimeDashboard from './pages/CrimeDashboard'
import DisasterDashboard from './pages/DisasterDashboard'
import PipelineAudit from './newsintel/pages/PipelineAudit'
import CropDashboard from './newsintel/pages/CropDashboard'
import { useData } from './hooks/useData'

export default function App() {
  const data = useData()

  return (
    <Layout>
      <Routes>
        <Route path="/" element={<Navigate to="/overview" replace />} />
        <Route path="/overview"  element={<Overview data={data} />} />
        <Route path="/accidents" element={<AccidentDashboard data={data} />} />
        <Route path="/crime"     element={<CrimeDashboard data={data} />} />
        <Route path="/disasters" element={<DisasterDashboard data={data} />} />
        <Route path="/crops"      element={<CropDashboard />} />
        <Route path="/audit"     element={<PipelineAudit />} />
      </Routes>
    </Layout>
  )
}
