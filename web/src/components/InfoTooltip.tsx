import { useEffect, useId, useLayoutEffect, useRef, useState } from 'react';
import { InfoIcon } from './Icons.tsx';

interface InfoTooltipProps {
  content: string;
  ariaLabel: string;
  title?: string;
  triggerText?: string;
  align?: 'left' | 'right' | 'center';
}

export function InfoTooltip({
  content,
  ariaLabel,
  title,
  triggerText,
  align = 'left',
}: InfoTooltipProps) {
  const [hovered, setHovered] = useState(false);
  const [focused, setFocused] = useState(false);
  const [pinned, setPinned] = useState(false);
  const wrapRef = useRef<HTMLSpanElement | null>(null);
  const popoverRef = useRef<HTMLSpanElement | null>(null);
  const tipId = useId();

  const open = hovered || focused || pinned;

  useLayoutEffect(() => {
    if (!open || !popoverRef.current) return;

    const clamp = () => {
      const el = popoverRef.current;
      if (!el) return;
      const baseTransform = align === 'center' ? 'translateX(-50%)' : '';
      el.style.transform = baseTransform;

      const pad = 12;
      const vw = window.innerWidth;
      const rect = el.getBoundingClientRect();
      let dx = 0;

      if (rect.right > vw - pad) {
        dx = vw - pad - rect.right;
      }
      if (rect.left + dx < pad) {
        dx = pad - rect.left;
      }

      if (Math.abs(dx) > 0.5) {
        el.style.transform =
          align === 'center'
            ? `translateX(calc(-50% + ${dx.toFixed(1)}px))`
            : `translateX(${dx.toFixed(1)}px)`;
      }
    };

    clamp();
    window.addEventListener('resize', clamp);
    return () => {
      window.removeEventListener('resize', clamp);
    };
  }, [open, align, content]);

  useEffect(() => {
    if (!open) return;
    const handleOutside = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        setPinned(false);
        setHovered(false);
        setFocused(false);
      }
    };
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setPinned(false);
        setHovered(false);
        setFocused(false);
      }
    };
    document.addEventListener('mousedown', handleOutside);
    document.addEventListener('keydown', handleKey);
    return () => {
      document.removeEventListener('mousedown', handleOutside);
      document.removeEventListener('keydown', handleKey);
    };
  }, [open]);

  return (
    <span
      ref={wrapRef}
      className="info-popover-wrap"
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
      onFocus={() => setFocused(true)}
      onBlur={(e) => {
        if (!wrapRef.current?.contains(e.relatedTarget as Node | null)) {
          setFocused(false);
        }
      }}
    >
      <button
        type="button"
        className={triggerText ? 'info-trigger info-trigger-with-text' : 'info-trigger'}
        aria-label={ariaLabel}
        aria-expanded={open}
        aria-describedby={open ? tipId : undefined}
        onClick={(e) => {
          e.stopPropagation();
          setPinned((v) => !v);
        }}
      >
        {triggerText && <span>{triggerText}</span>}
        <InfoIcon />
      </button>
      {open && (
        <span ref={popoverRef} id={tipId} className={`info-popover ${align}`} role="tooltip">
          {title && <strong className="info-popover-title">{title}</strong>}
          {content}
        </span>
      )}
    </span>
  );
}
