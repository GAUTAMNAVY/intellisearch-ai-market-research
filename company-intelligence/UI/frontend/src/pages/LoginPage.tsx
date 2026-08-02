import { useEffect, useState, FormEvent } from 'react';
import { useNavigate, Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import { Eye, EyeOff, LogIn, UserPlus } from 'lucide-react';
import { Button } from '@/components/ui/Button';
import { Input } from '@/components/ui/Input';
import { ResearchwireLogo } from '@/components/ui/ResearchwireLogo';
import { authApi } from '@/api/auth';
import { useAuthStore } from '@/stores/authStore';

type Mode = 'login' | 'register';

export function LoginPage() {
  const navigate = useNavigate();
  const { setUser } = useAuthStore();
  const [mode, setMode] = useState<Mode>('login');
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [showPw, setShowPw] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    authApi.primeCsrf().catch(() => {/* non-fatal */});
  }, []);

  const fill = (e: string, p: string) => { setEmail(e); setPassword(p); };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError('');
    setLoading(true);
    try {
      const data = mode === 'login'
        ? await authApi.login(email, password)
        : await authApi.register(name, email, password);
      setUser(data.user);
      navigate('/search');
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Authentication failed. Check your credentials.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-gray-50 flex items-center justify-center px-4">
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.4 }}
        className="w-full max-w-sm"
      >
        {/* Logo */}
        <div className="text-center mb-8">
          <Link to="/" className="inline-flex flex-col items-center gap-1 group">
            <ResearchwireLogo size="lg" />
            <p className="text-xs text-gray-400 mt-1">Company Intelligence Platform</p>
          </Link>
        </div>

        {/* Card */}
        <div className="rounded-2xl border border-gray-200 bg-white p-7 shadow-lg">
          {/* Tabs */}
          <div className="flex rounded-xl bg-gray-100 p-1 mb-6 gap-1">
            {(['login', 'register'] as Mode[]).map((m) => (
              <button
                key={m}
                onClick={() => { setMode(m); setError(''); }}
                className={`flex-1 rounded-lg py-2 text-sm font-medium transition-all ${
                  mode === m
                    ? 'bg-white text-gray-900 shadow-sm border border-gray-200'
                    : 'text-gray-500 hover:text-gray-700'
                }`}
              >
                {m === 'login' ? 'Sign In' : 'Register'}
              </button>
            ))}
          </div>

          <form onSubmit={handleSubmit} className="space-y-4">
            {mode === 'register' && (
              <Input
                label="Full Name"
                type="text"
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="Jane Smith"
                required
              />
            )}
            <Input
              label="Email"
              type="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="analyst@company.com"
              required
            />
            <Input
              label="Password"
              type={showPw ? 'text' : 'password'}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="••••••••"
              required
              rightIcon={
                <button type="button" onClick={() => setShowPw(!showPw)} className="text-gray-400 hover:text-gray-600 transition-colors">
                  {showPw ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                </button>
              }
            />

            {error && (
              <div className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-600">
                {error}
              </div>
            )}

            <Button type="submit" loading={loading} className="w-full gap-2 mt-2">
              {mode === 'login' ? <LogIn className="h-4 w-4" /> : <UserPlus className="h-4 w-4" />}
              {mode === 'login' ? 'Sign In' : 'Create Account'}
            </Button>
          </form>

          {/* Demo credentials */}
          {mode === 'login' && (
            <div className="mt-5 rounded-xl border border-gray-200 bg-gray-50 p-3">
              <p className="text-xs text-gray-500 font-medium mb-2">Demo credentials</p>
              <div className="space-y-1.5">
                <button
                  type="button"
                  onClick={() => fill('analyst@company-intel.com', 'analyst123')}
                  className="w-full text-left rounded-lg px-2.5 py-1.5 text-xs hover:bg-white transition-colors border border-transparent hover:border-gray-200"
                >
                  <span className="text-brand-600 font-mono">analyst@company-intel.com</span>
                  <span className="text-gray-400"> · analyst123</span>
                </button>
                <button
                  type="button"
                  onClick={() => fill('admin@company-intel.com', 'admin123')}
                  className="w-full text-left rounded-lg px-2.5 py-1.5 text-xs hover:bg-white transition-colors border border-transparent hover:border-gray-200"
                >
                  <span className="text-amber-600 font-mono">admin@company-intel.com</span>
                  <span className="text-gray-400"> · admin123</span>
                </button>
              </div>
            </div>
          )}
        </div>

        <p className="mt-4 text-center text-xs text-gray-400">
          <Link to="/" className="text-brand-600 hover:text-brand-700">← Back to home</Link>
        </p>
      </motion.div>
    </div>
  );
}
