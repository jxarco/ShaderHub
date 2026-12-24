import { toast } from 'sonner';

export const copyCode = (code: string) =>
    navigator.clipboard.writeText(code).then(
        () => void toast('Code copied'),
        () => void toast.error('This browser did not let ShaderHub copy the code')
    );
