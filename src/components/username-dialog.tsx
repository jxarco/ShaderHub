import { toast } from 'sonner';
import { HandleField } from '@/components/account-fields';
import { Form } from '@/components/form';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { accountProblem, chooseHandle } from '@/data/account';
import { AccountError } from '@/data/account-error';
import { handleProblem } from '@/data/profiles';

/** For an account that was left without a profile. */
export function UsernameDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
    return (
        <Dialog open={open} onOpenChange={onOpenChange}>
            <DialogContent className="gap-5 p-5">
                <DialogHeader>
                    <DialogTitle>Choose your username</DialogTitle>
                    <DialogDescription>It is the last step to finish your account.</DialogDescription>
                </DialogHeader>
                <Form
                    submit="Finish"
                    working="Saving it"
                    explain={(error) => accountProblem(error, 'handle')}
                    onSubmit={async (value) => {
                        const handle = value('handle').trim();
                        const problem = handleProblem(handle);
                        if (problem) throw new AccountError(problem);
                        const user = await chooseHandle(handle);
                        toast(`Welcome, ${user.name}`);
                    }}
                >
                    <HandleField />
                </Form>
            </DialogContent>
        </Dialog>
    );
}
