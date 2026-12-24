import { Plus } from 'lucide-react';
import { Link, NavLink, Outlet, ScrollRestoration } from 'react-router';
import { AccountMenu } from '@/components/account-menu';
import { ThemeToggle } from '@/components/theme-toggle';
import { Button } from '@/components/ui/button';
import { cn } from '@/lib/utils';

const LINKS = [
    { to: '/explore', label: 'Explore' },
    { to: '/learn', label: 'Learn' },
    { to: '/docs', label: 'Docs' }
];

/** Every page except the editor, which needs the whole screen. */
export function SiteLayout() {
    return (
        <>
            <header className="flex items-center gap-x-3 border-b px-4 py-3 sm:gap-x-7 lg:px-10">
                <Link to="/" className="flex shrink-0 items-center gap-2.5 rounded-md font-semibold outline-none focus-visible:ring-3 focus-visible:ring-ring/50">
                    <img src="/favicon.png" alt="" className="size-7" />
                    <span className="max-sm:sr-only">ShaderHub</span>
                </Link>
                <nav aria-label="Main" className="flex gap-4 text-sm sm:gap-5.5">
                    {LINKS.map(({ to, label }) => (
                        <NavLink
                            key={to}
                            to={to}
                            className={({ isActive }) => cn('rounded-md py-2 outline-none hover:text-foreground focus-visible:ring-3 focus-visible:ring-ring/50', isActive ? 'text-foreground' : 'text-muted-foreground')}
                        >
                            {label}
                        </NavLink>
                    ))}
                </nav>
                <div className="ml-auto flex items-center gap-1 sm:gap-2">
                    <Button asChild size="lg" className="sm:px-3.5">
                        <Link to="/new">
                            <Plus /> <span className="max-sm:sr-only">New shader</span>
                        </Link>
                    </Button>
                    <ThemeToggle />
                    <AccountMenu />
                </div>
            </header>
            <Outlet />
            <ScrollRestoration />
        </>
    );
}
