import { useEffect, useId, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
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
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const popoverRef = useRef<HTMLSpanElement | null>(null);
  const tipId = useId();

  const open = hovered || focused || pinned;

  useLayoutEffect(() => {
    if (!open || !triggerRef.current || !popoverRef.current) return;
    window.dispatchEvent(new CustomEvent('thermorna-tooltip-open', { detail: tipId }));

    const position = () => {
      const trigger = triggerRef.current;
      const el = popoverRef.current;
      if (!trigger || !el) return;

      const pad = 8;
      const gap = 8;
      const flipMargin = 12;
      const vw = Math.min(
        window.innerWidth,
        document.documentElement.clientWidth || window.innerWidth,
      );
      const vh = window.innerHeight;

      // Measure natural dimensions at origin before placing to avoid edge shrink-wrap distortion.
      el.style.left = '0px';
      el.style.top = '0px';

      const triggerRect = trigger.getBoundingClientRect();
      const popRect = el.getBoundingClientRect();
      const popWidth = popRect.width;
      const popHeight = popRect.height;

      let left: number;
      if (align === 'right') {
        left = triggerRect.right - popWidth;
      } else if (align === 'center') {
        left = triggerRect.left + triggerRect.width / 2 - popWidth / 2;
      } else {
        left = triggerRect.left;
      }
      const maxLeft = Math.max(pad, vw - popWidth - pad);
      left = Math.min(Math.max(pad, left), maxLeft);

      let top: number;
      if (triggerRect.bottom + popHeight + flipMargin > vh) {
        top = triggerRect.top - popHeight - gap;
      } else {
        top = triggerRect.bottom + gap;
      }
      const maxTop = Math.max(pad, vh - popHeight - pad);
      top = Math.min(Math.max(pad, top), maxTop);

      el.style.left = `${(Math.floor(left * 10) / 10).toFixed(1)}px`;
      el.style.top = `${(Math.floor(top * 10) / 10).toFixed(1)}px`;
    };

    position();
    window.addEventListener('resize', position);
    window.addEventListener('scroll', position, true);
    const ro =
      typeof ResizeObserver !== 'undefined' ? new ResizeObserver(position) : null;
    if (ro && popoverRef.current) {
      ro.observe(popoverRef.current);
    }
    return () => {
      window.removeEventListener('resize', position);
      window.removeEventListener('scroll', position, true);
      ro?.disconnect();
    };
  }, [open, align, content, title, tipId]);

  useEffect(() => {
    if (!open) return;
    const handleOtherOpen = (e: Event) => {
      if ((e as CustomEvent<string>).detail !== tipId) {
        setPinned(false);
        setHovered(false);
        setFocused(false);
      }
    };
    const handleOutside = (e: MouseEvent | TouchEvent) => {
      const target = e.target as Node;
      const inWrap = wrapRef.current?.contains(target) ?? false;
      const inPopover = popoverRef.current?.contains(target) ?? false;
      if (!inWrap && !inPopover) {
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
    window.addEventListener('thermorna-tooltip-open', handleOtherOpen);
    document.addEventListener('mousedown', handleOutside);
    document.addEventListener('touchstart', handleOutside, { passive: true });
    document.addEventListener('keydown', handleKey);
    return () => {
      window.removeEventListener('thermorna-tooltip-open', handleOtherOpen);
      document.removeEventListener('mousedown', handleOutside);
      document.removeEventListener('touchstart', handleOutside);
      document.removeEventListener('keydown', handleKey);
    };
  }, [open, tipId]);

  const popover =
    open && typeof document !== 'undefined'
      ? createPortal(
          <span
            ref={popoverRef}
            id={tipId}
            className="info-popover"
            role="tooltip"
            onClick={(e) => e.stopPropagation()}
            onMouseEnter={() => setHovered(true)}
            onMouseLeave={() => setHovered(false)}
          >
            {title && <strong className="info-popover-title">{title}</strong>}
            {content}
          </span>,
          document.body,
        )
      : null;

  return (
    <span
      ref={wrapRef}
      className="info-popover-wrap"
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
      onFocus={() => setFocused(true)}
      onBlur={(e) => {
        const next = e.relatedTarget as Node | null;
        if (!wrapRef.current?.contains(next) && !popoverRef.current?.contains(next)) {
          setFocused(false);
        }
      }}
    >
      <button
        ref={triggerRef}
        type="button"
        className={triggerText ? 'info-trigger info-trigger-with-text' : 'info-trigger'}
        aria-label={ariaLabel}
        aria-expanded={open}
        aria-describedby={open ? tipId : undefined}
        onClick={(e) => {
          e.stopPropagation();
          if (pinned) {
            setPinned(false);
            setHovered(false);
            setFocused(false);
          } else {
            setPinned(true);
          }
        }}
      >
        {triggerText && <span>{triggerText}</span>}
        <InfoIcon />
      </button>
      {popover}
    </span>
  );
}
