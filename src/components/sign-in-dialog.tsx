import { useState, type ReactNode } from 'react';
import { toast } from 'sonner';
import { EmailField, HandleField, PasswordField } from '@/components/account-fields';
import { Field, Form } from '@/components/form';
import { Button } from '@/components/ui/button';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { accountProblem, sendRecovery, signIn, signUp } from '@/data/account';
import { AccountError } from '@/data/account-error';
import { handleProblem } from '@/data/profiles';

type View = 'sign-in' | 'sign-up' | 'recover' | 'sent';

const TITLES: Record<View, { title: string; text: string }> = {
    'sign-in': { title: 'Sign in', text: 'Accounts from shaderhub.dev work here too.' },
    'sign-up': { title: 'Create an account', text: 'It is free, and only needed to share what you make.' },
    recover: { title: 'Recover your password', text: 'We will send you a link to choose a new one.' },
    sent: { title: 'Check your email', text: 'If that email has an account, it will get a link to choose a new password. It works for an hour.' }
};

/** The ways into an account: signing in, creating one, and getting a forgotten password back. */
export function SignInDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
    return (
        <Dialog open={open} onOpenChange={onOpenChange}>
            <DialogContent className="max-h-[calc(100dvh-2rem)] gap-5 overflow-y-auto p-5">
                {/* Inside, so that it starts again every time it opens */}
                <Views onDone={() => onOpenChange(false)} />
            </DialogContent>
        </Dialog>
    );
}

function Views({ onDone }: { onDone: () => void }) {
    const [view, setView] = useState<View>('sign-in');
    /** Kept from one form to the next. */
    const [email, setEmail] = useState('');
    const { title, text } = TITLES[view];
    const go = (label: string, to: View) => (
        <Button variant="link" className="h-auto p-0" onClick={() => setView(to)}>
            {label}
        </Button>
    );
    return (
        <>
            <DialogHeader>
                <DialogTitle>{title}</DialogTitle>
                <DialogDescription>{text}</DialogDescription>
            </DialogHeader>
            {view === 'sign-in' && (
                <>
                    <Form
                        key={view}
                        submit="Sign in"
                        working="Signing in"
                        explain={(error) => accountProblem(error, 'sign-in')}
                        onSubmit={async (value) => {
                            setEmail(value('email').trim());
                            const user = await signIn(value('email').trim(), value('password'));
                            toast(`Signed in as ${user.name}`);
                            onDone();
                        }}
                    >
                        <EmailField defaultValue={email} autoFocus />
                        <PasswordField label="Password" name="password" />
                    </Form>
                    <Others>
                        {go('Create an account', 'sign-up')}
                        {go('Forgot your password?', 'recover')}
                    </Others>
                </>
            )}
            {view === 'sign-up' && (
                <>
                    <Form
                        key={view}
                        submit="Create account"
                        working="Creating your account"
                        explain={(error) => accountProblem(error, 'sign-up')}
                        onSubmit={async (value) => {
                            const handle = value('handle').trim();
                            const problem = handleProblem(handle);
                            if (problem) throw new AccountError(problem);
                            setEmail(value('email').trim());
                            const user = await signUp({ handle, name: value('name').trim(), email: value('email').trim(), password: value('password') });
                            toast(`Welcome, ${user.name}`, { description: `We have sent a link to ${user.email} to confirm that it is yours.` });
                            onDone();
                        }}
                    >
                        <HandleField />
                        <Field label="Name (optional)" name="name" autoComplete="name" maxLength={64} />
                        <EmailField defaultValue={email} />
                        <PasswordField label="Password" name="password" isNew />
                    </Form>
                    <Others>{go('I already have an account', 'sign-in')}</Others>
                </>
            )}
            {view === 'recover' && (
                <>
                    <Form
                        key={view}
                        submit="Send the link"
                        working="Sending it"
                        explain={(error) => accountProblem(error, 'send')}
                        onSubmit={async (value) => {
                            setEmail(value('email').trim());
                            await sendRecovery(value('email').trim());
                            setView('sent');
                        }}
                    >
                        <EmailField defaultValue={email} autoFocus />
                    </Form>
                    <Others>{go('Back to sign in', 'sign-in')}</Others>
                </>
            )}
            {view === 'sent' && (
                <Button size="lg" onClick={onDone}>
                    Done
                </Button>
            )}
        </>
    );
}

const Others = ({ children }: { children: ReactNode }) => <div className="flex flex-wrap justify-between gap-x-4 gap-y-2">{children}</div>;
