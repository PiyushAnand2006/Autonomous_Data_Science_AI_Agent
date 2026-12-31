import React, { useState, useEffect } from 'react';
import { Sidebar } from './components/Sidebar';
import { ThemeSwitch } from './components/ThemeSwitch';
import { SettingsDrawer } from './components/SettingsDrawer';
import { Dashboard } from './pages/Dashboard';
import { Leaderboard } from './pages/Leaderboard';
import { Visualizations } from './pages/Visualizations';
import { Report } from './pages/Report';
import { Artifacts } from './pages/Artifacts';
import { account, getSettings } from './api';

export default function App() {
  const [session, setSession] = useState(null);
  const [error, setError] = useState('');
  useEffect(() => {
    const expire = () => setSession({ required: true });
    window.addEventListener('session-expired', expire);
    account('me').then(result => {
      if (result.user && result.user !== sessionStorage.getItem('aads_user')) clearWorkspace();
      if (result.user) sessionStorage.setItem('aads_user', result.user);
      if (result.last_run && !sessionStorage.getItem('aads_run')) sessionStorage.setItem('aads_run', result.last_run);
      setSession(result);
    }).catch(e => setError(e.message));
    return () => window.removeEventListener('session-expired', expire);
  }, []);

  async function signIn(event) {
    event.preventDefault();
    setError('');
    const form = new FormData(event.currentTarget);
    try {
      const result = await account('login', Object.fromEntries(form));
      if (sessionStorage.getItem('aads_user') !== result.user) clearWorkspace();
      sessionStorage.setItem('aads_user', result.user);
      const info = await account('me');
      if (info.last_run) sessionStorage.setItem('aads_run', info.last_run);
      setSession(info);
    } catch (e) { setError(e.message); }
  }

  function clearWorkspace() {
    for (const key of ['aads_user', 'aads_preferences', 'aads_run']) sessionStorage.removeItem(key);
  }

  async function signOut() {
    try {
      await account('logout');
      clearWorkspace();
      setSession({ required: true });
    } catch (e) { setError('Sign out failed. Please retry.'); }
  }

  if (!session) return <main role="status">{error || 'Connecting to AUDAS…'}{error && <button onClick={() => location.reload()}>Retry</button>}</main>;
  if (session.required) return (
    <main style={{ maxWidth: 400, margin: '12vh auto', padding: 24 }}>
      <h1>Sign in to AUDAS</h1>
      <form onSubmit={signIn} style={{ display: 'grid', gap: 16 }}>
        <label>Username<input className="input" name="username" autoComplete="username" required /></label>
        <label>Password<input className="input" name="password" type="password" autoComplete="current-password" required /></label>
        {error && <div role="alert">{error}</div>}
        <button className="btn btn-primary" type="submit">Sign in</button>
      </form>
    </main>
  );
  return <>{error && <div role="alert">{error}</div>}<Workspace user={session.user} signOut={signOut} /></>;
}

function Workspace({ user, signOut }) {
  const [activeTab, setActiveTab] = useState('dashboard');
  const [isSettingsOpen, setIsSettingsOpen] = useState(false);
  const [settings, setSettings] = useState({
    execution_mode: 'local',
    selected_provider: 'openrouter',
    selected_model: '',
    autonomy: 'fully_autonomous',
    engine: 'pandas',
    random_seed: 42,
    api_keys: {},
  });

  // Fresh in-memory session only — same policy as the original frontend.
  const [currentResult, setCurrentResult] = useState(null);

  useEffect(() => {
    try {
      localStorage.removeItem('aads_latest_result');
    } catch (e) {
      /* ignore */
    }
    loadInitialSettings();
  }, []);

  const loadInitialSettings = async () => {
    try {
      const res = await getSettings();
      if (res.settings) {
        setSettings((prev) => ({
          ...prev,
          ...res.settings,
          execution_mode: 'local', // Always default to Local mode on reload
        }));
      }
    } catch (e) {
      console.warn('Backend not ready yet, using defaults', e);
    }
  };

  const tabViews = {
    dashboard: (
      <Dashboard
        settings={settings}
        setSettings={setSettings}
        onOpenSettings={() => setIsSettingsOpen(true)}
        currentResult={currentResult}
        setCurrentResult={setCurrentResult}
        onNavigateTab={setActiveTab}
      />
    ),
    leaderboard: <Leaderboard result={currentResult} />,
    visualizations: <Visualizations result={currentResult} />,
    report: <Report result={currentResult} />,
    artifacts: <Artifacts result={currentResult} />,
  };

  return (
    <div className="app-shell">
      <Sidebar user={user} signOut={signOut}
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        onOpenSettings={() => setIsSettingsOpen(true)}
        executionMode={settings.execution_mode}
      />

      <main className="app-main">
        <div className="content-col" key={activeTab}>
          {tabViews[activeTab]}
        </div>
      </main>

      <ThemeSwitch />

      <SettingsDrawer
        isOpen={isSettingsOpen}
        onClose={() => setIsSettingsOpen(false)}
        onSettingsSaved={(newSettings) => {
          setSettings((prev) => {
            if (newSettings.execution_mode && newSettings.execution_mode !== prev.execution_mode) {
              setCurrentResult(null);
            }
            return { ...prev, ...newSettings };
          });
        }}
      />
    </div>
  );
}
