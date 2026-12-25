import { AtSign, LogOut, Settings2, User as UserIcon } from 'lucide-react';
import { useState } from 'react';
import { Link } from 'react-router';
import { toast } from 'sonner';
import { SignInDialog } from '@/components/sign-in-dialog';
import { Button } from '@/components/ui/button';
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuLabel, DropdownMenuSeparator, DropdownMenuTrigger } from '@/components/ui/dropdown-menu';
import { UserAvatar } from '@/components/user-avatar';
import { UsernameDialog } from '@/components/username-dialog';
import { signOut, type User } from '@/data/account';
import { profilePath } from '@/data/profiles';
import { useSession } from '@/hooks/use-session';

/** The way in, or the avatar of whoever is signed in. */
export function AccountMenu() {
    const { status, user } = useSession();
    const [signingIn, setSigningIn] = useState(false);
    if (status === 'checking') return <span aria-hidden className="size-8 rounded-full bg-secondary motion-safe:animate-pulse" />;
    if (user) return <UserMenu user={user} />;
    return (
        <>
            <Button variant="outline" size="lg" className="max-sm:size-8" onClick={() => setSigningIn(true)}>
                <UserIcon className="sm:hidden" />
                <span className="max-sm:sr-only">Sign in</span>
            </Button>
            <SignInDialog open={signingIn} onOpenChange={setSigningIn} />
        </>
    );
}

function UserMenu({ user: { name, profile, needsHandle } }: { user: User }) {
    const [choosing, setChoosing] = useState(true);
    const leave = () =>
        signOut().then(
            () => toast('Signed out'),
            () => toast.error('Could not sign out', { description: 'Check your connection and try again.' })
        );
    return (
        <>
            <DropdownMenu>
                <DropdownMenuTrigger aria-label={`Account of ${name}`} className="rounded-full outline-none focus-visible:ring-3 focus-visible:ring-ring/50">
                    <UserAvatar name={name} picture={profile?.avatar ?? null} />
                </DropdownMenuTrigger>
                <DropdownMenuContent align="end" className="w-52">
                    <DropdownMenuLabel className="grid">
                        <span className="truncate text-sm text-foreground">{name}</span>
                        {profile && profile.name !== profile.handle && <span className="truncate font-normal">@{profile.handle}</span>}
                    </DropdownMenuLabel>
                    <DropdownMenuSeparator />
                    {profile && (
                        <DropdownMenuItem asChild>
                            <Link to={profilePath(profile.handle)}>
                                <UserIcon /> Your profile
                            </Link>
                        </DropdownMenuItem>
                    )}
                    {needsHandle && (
                        <DropdownMenuItem onSelect={() => setChoosing(true)}>
                            <AtSign /> Choose your username
                        </DropdownMenuItem>
                    )}
                    <DropdownMenuItem asChild>
                        <Link to="/account">
                            <Settings2 /> Your account
                        </Link>
                    </DropdownMenuItem>
                    <DropdownMenuItem onSelect={() => void leave()}>
                        <LogOut /> Sign out
                    </DropdownMenuItem>
                </DropdownMenuContent>
            </DropdownMenu>
            <UsernameDialog open={needsHandle && choosing} onOpenChange={setChoosing} />
        </>
    );
}
