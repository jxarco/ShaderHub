import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { SORTS, type Sort } from '@/data/explore';

export function SortSelect({ value, onChange, className }: { value: Sort; onChange: (sort: Sort) => void; className?: string }) {
    return (
        <Select value={value} onValueChange={(value) => onChange(value as Sort)}>
            <SelectTrigger aria-label="Sort by" className={className}>
                <SelectValue />
            </SelectTrigger>
            <SelectContent>
                {Object.entries(SORTS).map(([value, label]) => (
                    <SelectItem key={value} value={value}>
                        {label}
                    </SelectItem>
                ))}
            </SelectContent>
        </Select>
    );
}
