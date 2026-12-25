import { BadgeCheck, CircleAlert } from 'lucide-react';
import { useState } from 'react';
import { toast } from 'sonner';
import { PasswordField } from '@/components/account-fields';
import { Form } from '@/components/form';
import { SignInDialog } from '@/components/sign-in-dialog';
import { Button } from '@/components/ui/button';
import { accountProblem, changePassword, sendVerification, type User } from '@/data/account';
import { useSession } from '@/hooks/use-session';

/** What only matters to the owner of an account. */
export function AccountPage() {
    const { status, user } = useSession();
    return (
        <main aria-busy={status === 'checking'} className="mx-auto w-full max-w-md px-4 pt-10 pb-16">
            <title>Your account - ShaderHub</title>
            <h1 className="mb-8 text-2xl font-semibold tracking-tight">Your account</h1>
            {status === 'out' && <SignedOut />}
            {user && (
                <div className="grid gap-10">
                    <Email user={user} />
                    <Password />
                </div>
            )}
        </main>
    );
}

function SignedOut() {
    const [open, setOpen] = useState(false);
    return (
        <div className="grid justify-items-start gap-4">
            <p className="text-muted-foreground">Sign in to see it.</p>
            <Button size="lg" onClick={() => setOpen(true)}>
                Sign in
            </Button>
            <SignInDialog open={open} onOpenChange={setOpen} />
        </div>
    );
}

function Email({ user: { email, verified } }: { user: User }) {
    const [state, setState] = useState<'idle' | 'sending' | 'sent'>('idle');
    const send = async () => {
        if (state === 'sending') return;
        setState('sending');
        try {
            await sendVerification();
            setState('sent');
        } catch (error) {
            setState('idle');
            toast.error('The email could not be sent', { description: accountProblem(error, 'send') });
        }
    };
    return (
        <section className="grid justify-items-start gap-3">
            <h2 className="text-lg font-semibold">Email</h2>
            <p className="max-w-full break-words">{email}</p>
            {verified ? (
                <p className="flex items-center gap-1.5 text-success">
                    <BadgeCheck className="size-4" /> Confirmed
                </p>
            ) : (
                <>
                    <p className="flex items-center gap-1.5 text-muted-foreground">
                        <CircleAlert className="size-4 shrink-0" /> Not confirmed yet
                    </p>
                    {state === 'sent' ? (
                        <p role="status">We have sent you a link. Open it to confirm that this email is yours.</p>
                    ) : (
                        <Button variant="outline" size="lg" aria-disabled={state === 'sending'} onClick={() => void send()}>
                            {state === 'sending' ? 'Sending it' : 'Send me a link to confirm it'}
                        </Button>
                    )}
                </>
            )}
        </section>
    );
}

function Password() {
    return (
        <section className="grid gap-4">
            <h2 className="text-lg font-semibold">Password</h2>
            <Form
                submit="Change password"
                working="Changing it"
                explain={(error) => accountProblem(error, 'password')}
                onSubmit={async (value, form) => {
                    await changePassword(value('current'), value('next'));
                    form.reset();
                    toast('Your password has changed');
                }}
            >
                <PasswordField label="Current password" name="current" />
                <PasswordField label="New password" name="next" isNew />
            </Form>
        </section>
    );
}
