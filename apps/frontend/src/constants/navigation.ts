export interface NavItem { to: string; label: string; icon: string }
export interface NavSection { title: string; items: NavItem[] }

export const NAV_SECTIONS: NavSection[] = [
  {
    title: 'Dashboards',
    items: [
      { to: '/overview',   label: 'Overview',        icon: '⬡' },
      { to: '/accidents',  label: 'Accidents',       icon: '🚗' },
      { to: '/crime',      label: 'Crime',           icon: '🔴' },
      { to: '/disasters',  label: 'Disasters',       icon: '🌊' },
      { to: '/crops',      label: 'Crop Reports',    icon: '🌾' },
    ],
  },
  {
    title: 'Pipeline',
    items: [
      { to: '/pipeline',   label: 'Pipeline Status', icon: '⚡' },
      { to: '/audit',      label: 'Data Audit',      icon: '🔭' },
    ],
  },
  {
    title: 'Events',
    items: [
      { to: '/events',     label: 'All Events',      icon: '📋' },
      { to: '/kg',         label: 'Knowledge Graph', icon: '🕸️' },
    ],
  },
  {
    title: 'Data',
    items: [
      { to: '/articles',   label: 'Articles',        icon: '📰' },
    ],
  },
  {
    title: 'ML Platform',
    items: [
      { to: '/ml/models',  label: 'Model Registry',  icon: '🧠' },
      { to: '/ml/reports', label: 'Eval Reports',    icon: '📊' },
    ],
  },
]
