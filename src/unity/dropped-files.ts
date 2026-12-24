import { isUnityFile, type UnityFile } from '@/format/unity/accepted';

/** What Unity generates, and other folders that never have graphs. */
const SKIPPED = /^(\..*|Library|Temp|Logs|obj|Builds?|node_modules)$/;

/** The useful files of something dropped, which can have folders. */
export async function droppedFiles(transfer: DataTransfer): Promise<UnityFile[]> {
    // The list empties itself as soon as this function waits for something
    const entries = [...transfer.items].filter(({ kind }) => kind === 'file').map((item) => item.webkitGetAsEntry() ?? item.getAsFile()).filter((entry) => entry !== null);
    const found: UnityFile[] = [];
    const visit = async (entry: FileSystemEntry): Promise<void> => {
        if (entry.isFile) {
            const path = entry.fullPath.replace(/^\//, '');
            if (!isUnityFile(path)) return;
            const file = await new Promise<File>((resolve, reject) => (entry as FileSystemFileEntry).file(resolve, reject));
            found.push({ path, data: file });
            return;
        }
        if (SKIPPED.test(entry.name)) return;
        const reader = (entry as FileSystemDirectoryEntry).createReader();
        // It gives up to 100 each time
        for (;;) {
            const some = await new Promise<FileSystemEntry[]>((resolve, reject) => reader.readEntries(resolve, reject));
            if (!some.length) return;
            await Promise.all(some.map(visit));
        }
    };
    await Promise.all(entries.map((entry) => (entry instanceof File ? void (isUnityFile(entry.name) && found.push({ path: entry.name, data: entry })) : visit(entry))));
    return found;
}

export const chosenFiles = (files: FileList | null): UnityFile[] =>
    [...(files ?? [])].map((file) => ({ path: file.webkitRelativePath || file.name, data: file })).filter(({ path }) => isUnityFile(path) && !path.split('/').some((folder) => SKIPPED.test(folder)));
