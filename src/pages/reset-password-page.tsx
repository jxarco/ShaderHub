import { useState } from 'react';
import { PasswordField } from '@/components/account-fields';
import { Form } from '@/components/form';
import { SignInDialog } from '@/components/sign-in-dialog';
import { Button } from '@/components/ui/button';
import { accountProblem, resetPassword } from '@/data/account';
import { useEmailToken } from '@/hooks/use-email-token';
import { useSession } from '@/hooks/use-session';
import { NoticePage } from '@/pages/notice-page';

/** Where the link to recover a password leads. */
export function ResetPasswordPage() {
    const token = useEmailToken();
    const [done, setDone] = useState(false);
    const [signingIn, setSigningIn] = useState(false);
    const { status } = useSession();

    if (!token) return <NoticePage title="This link is not complete" text="Open it again from the email, or ask for another one from Sign in." action={{ to: '/', label: 'Go to the home page' }} />;
    if (done && status === 'in') return <NoticePage title="Your password has changed" text="Use the new one the next time you sign in." action={{ to: '/', label: 'Go to the home page' }} />;
    return (
        <main className="mx-auto w-full max-w-sm px-4 py-16">
            <title>Choose a new password - ShaderHub</title>
            {done ? (
                <div className="grid justify-items-center gap-4 text-center">
                    <div role="status">
                        <h1 className="text-xl font-semibold">Your password has changed</h1>
                        <p className="mt-1 text-muted-foreground">You can sign in with the new one.</p>
                    </div>
                    <Button size="lg" onClick={() => setSigningIn(true)}>
                        Sign in
                    </Button>
                    <SignInDialog open={signingIn} onOpenChange={setSigningIn} />
                </div>
            ) : (
                <>
                    <h1 className="mb-6 text-xl font-semibold">Choose a new password</h1>
                    <Form
                        submit="Change password"
                        working="Changing it"
                        explain={(error) => accountProblem(error, 'link')}
                        onSubmit={async (value) => {
                            await resetPassword(token, value('password'));
                            setDone(true);
                        }}
                    >
                        <PasswordField label="New password" name="password" isNew />
                    </Form>
                </>
            )}
        </main>
    );
}
