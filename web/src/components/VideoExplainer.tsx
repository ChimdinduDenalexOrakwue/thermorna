import { useCallback, useEffect, useRef, useState } from 'react';
import { createPortal, flushSync } from 'react-dom';
import {
  configureInlineMobileVideo,
  formatVideoErrorTelemetry,
  prepareSafeWebVttCaptions,
  readVideoErrorDiagnostics,
  withRetryParam,
  type VideoErrorDiagnostics,
} from './webvttCaptions.ts';

export interface VideoExplainerProps {
  slug: string;
  title: string;
  duration: string;
  version?: string;
  variant?: 'band' | 'inline';
}

const VIDEO_STREAM_BASE = 'https://denalex-computational-science.pages.dev/videos';

function ExpandIcon() {
  return (
    <svg width="13" height="13" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <path
        d="M2.5 6V2.5H6M10 2.5H13.5V6M13.5 10V13.5H10M6 13.5H2.5V10"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function VideoErrorFallback({
  error,
  videoUrl,
  onRetry,
  inLightbox = false,
}: {
  error: VideoErrorDiagnostics;
  videoUrl: string;
  onRetry: () => void;
  inLightbox?: boolean;
}) {
  return (
    <div
      className="video-error-fallback"
      role="status"
      aria-live="polite"
      data-video-error-code={error.code === null ? '' : String(error.code)}
      style={{
        marginTop: inLightbox ? 0 : '8px',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        flexWrap: 'wrap',
        gap: '8px 12px',
        padding: '8px 12px',
        borderRadius: '4px',
        background: '#14181f',
        border: '1px solid rgba(244, 247, 251, 0.16)',
        color: 'rgba(244, 247, 251, 0.9)',
        fontFamily: 'var(--font-sans)',
        fontSize: '12px',
        lineHeight: 1.35,
      }}
    >
      <div
        style={{
          display: 'inline-flex',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: '4px 8px',
          minWidth: 0,
        }}
      >
        <span>Video unavailable.</span>
        <span
          className="video-error-telemetry mono"
          style={{
            color: 'rgba(244, 247, 251, 0.62)',
            fontFamily: 'var(--font-mono)',
            fontSize: '11px',
            whiteSpace: 'nowrap',
          }}
        >
          {formatVideoErrorTelemetry(error)}
        </span>
      </div>
      <div
        style={{
          display: 'inline-flex',
          alignItems: 'center',
          gap: '8px',
          flexShrink: 0,
        }}
      >
        <button type="button" className="video-lightbox-close" onClick={onRetry}>
          Retry
        </button>
        <a
          href={videoUrl}
          target="_blank"
          rel="noreferrer"
          className="video-lightbox-close"
          style={{ textDecoration: 'none' }}
        >
          Open MP4
        </a>
      </div>
    </div>
  );
}

export function VideoExplainer({
  slug,
  title,
  duration,
  version,
  variant = 'band',
}: VideoExplainerProps) {
  const videoKey = `${slug}:${version ?? ''}`;

  const [inlineActive, setInlineActive] = useState(false);
  const [lightboxOpen, setLightboxOpen] = useState(false);
  const [inlineRetryState, setInlineRetryState] = useState<{ key: string; attempt: number }>({
    key: '',
    attempt: 0,
  });
  const [modalRetryState, setModalRetryState] = useState<{ key: string; attempt: number }>({
    key: '',
    attempt: 0,
  });
  const [inlineErrorState, setInlineErrorState] = useState<{
    key: string;
    diag: VideoErrorDiagnostics;
  } | null>(null);
  const [modalErrorState, setModalErrorState] = useState<{
    key: string;
    diag: VideoErrorDiagnostics;
  } | null>(null);

  const inlineRetryAttemptRef = useRef<{ key: string; attempt: number }>({ key: '', attempt: 0 });
  const modalRetryAttemptRef = useRef<{ key: string; attempt: number }>({ key: '', attempt: 0 });
  const inlinePendingAutoPlayRef = useRef(false);
  const modalPendingAutoPlayRef = useRef(false);
  const inlineCaptionsRef = useRef<(() => void) | null>(null);
  const modalCaptionsRef = useRef<(() => void) | null>(null);

  const inlineVideoRef = useRef<HTMLVideoElement | null>(null);
  const modalVideoRef = useRef<HTMLVideoElement | null>(null);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const inlineExpandBtnRef = useRef<HTMLButtonElement | null>(null);
  const posterExpandBtnRef = useRef<HTMLButtonElement | null>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);
  const resumeTimeRef = useRef(0);

  const posterSrc = `/videos/${slug}.jpg`;
  const captionsSrc = `/videos/${slug}.vtt`;
  const versionQuery = version ? `?v=${encodeURIComponent(version)}` : '';
  const videoUrl = `${VIDEO_STREAM_BASE}/${slug}.mp4${versionQuery}`;

  const inlineRetryAttempt = inlineRetryState.key === videoKey ? inlineRetryState.attempt : 0;
  const modalRetryAttempt = modalRetryState.key === videoKey ? modalRetryState.attempt : 0;
  const inlineError =
    inlineErrorState && inlineErrorState.key === videoKey ? inlineErrorState.diag : null;
  const modalError =
    modalErrorState && modalErrorState.key === videoKey ? modalErrorState.diag : null;

  useEffect(() => {
    setInlineActive(false);
    setLightboxOpen(false);
    setInlineErrorState(null);
    setModalErrorState(null);
    inlineRetryAttemptRef.current = { key: videoKey, attempt: 0 };
    modalRetryAttemptRef.current = { key: videoKey, attempt: 0 };
    inlinePendingAutoPlayRef.current = false;
    modalPendingAutoPlayRef.current = false;
    setInlineRetryState({ key: videoKey, attempt: 0 });
    setModalRetryState({ key: videoKey, attempt: 0 });
    resumeTimeRef.current = 0;
  }, [videoKey]);

  useEffect(() => {
    if (!inlineActive) return;
    const el = inlineVideoRef.current;
    if (!el) return;
    const handle = prepareSafeWebVttCaptions(el, captionsSrc);
    inlineCaptionsRef.current = handle.onLoadedMetadata;
    return () => {
      inlineCaptionsRef.current = null;
      handle.cleanup();
    };
  }, [inlineActive, videoKey, captionsSrc]);

  useEffect(() => {
    if (!lightboxOpen) return;
    const el = modalVideoRef.current;
    if (!el) return;
    const handle = prepareSafeWebVttCaptions(el, captionsSrc);
    modalCaptionsRef.current = handle.onLoadedMetadata;
    return () => {
      modalCaptionsRef.current = null;
      handle.cleanup();
    };
  }, [lightboxOpen, videoKey, captionsSrc]);

  useEffect(() => {
    if (!inlineActive || inlineRetryAttempt <= 0 || !inlinePendingAutoPlayRef.current) return;
    inlinePendingAutoPlayRef.current = false;
    const el = inlineVideoRef.current;
    if (el) {
      configureInlineMobileVideo(el);
      el.play().catch(() => {});
    }
  }, [inlineActive, inlineRetryAttempt, videoKey]);

  useEffect(() => {
    if (!lightboxOpen || modalRetryAttempt <= 0 || !modalPendingAutoPlayRef.current) return;
    modalPendingAutoPlayRef.current = false;
    const el = modalVideoRef.current;
    if (el) {
      configureInlineMobileVideo(el);
      el.play().catch(() => {});
    }
  }, [lightboxOpen, modalRetryAttempt, videoKey]);

  const startInline = useCallback(() => {
    inlineRetryAttemptRef.current = { key: videoKey, attempt: 0 };
    inlinePendingAutoPlayRef.current = false;
    flushSync(() => {
      setInlineErrorState(null);
      setInlineRetryState({ key: videoKey, attempt: 0 });
      setInlineActive(true);
    });
    const el = inlineVideoRef.current;
    if (el) {
      configureInlineMobileVideo(el);
      el.play().catch(() => {});
    }
  }, [videoKey]);

  const retryInline = useCallback(() => {
    const current =
      inlineRetryAttemptRef.current.key === videoKey ? inlineRetryAttemptRef.current.attempt : 0;
    const nextAttempt = current + 1;
    inlineRetryAttemptRef.current = { key: videoKey, attempt: nextAttempt };
    inlinePendingAutoPlayRef.current = false;
    flushSync(() => {
      setInlineErrorState(null);
      setInlineRetryState({ key: videoKey, attempt: nextAttempt });
    });
    const el = inlineVideoRef.current;
    if (el) {
      configureInlineMobileVideo(el);
      el.play().catch(() => {});
    }
  }, [videoKey]);

  const retryModal = useCallback(() => {
    const current =
      modalRetryAttemptRef.current.key === videoKey ? modalRetryAttemptRef.current.attempt : 0;
    const nextAttempt = current + 1;
    modalRetryAttemptRef.current = { key: videoKey, attempt: nextAttempt };
    modalPendingAutoPlayRef.current = false;
    flushSync(() => {
      setModalErrorState(null);
      setModalRetryState({ key: videoKey, attempt: nextAttempt });
    });
    const el = modalVideoRef.current;
    if (el) {
      configureInlineMobileVideo(el);
      el.play().catch(() => {});
    }
  }, [videoKey]);

  const closeLightbox = useCallback(() => {
    const modalEl = modalVideoRef.current;
    if (modalEl) {
      resumeTimeRef.current = modalEl.currentTime || resumeTimeRef.current;
      try {
        modalEl.pause();
      } catch {
        // Ignore pause errors during teardown.
      }
    }

    const inlineEl = inlineVideoRef.current;
    if (inlineEl) {
      try {
        inlineEl.pause();
      } catch {
        // Ignore pause errors during teardown.
      }
      const targetTime = resumeTimeRef.current;
      if (targetTime > 0) {
        const syncInline = () => {
          try {
            inlineEl.currentTime = targetTime;
          } catch {
            // Ignore seek errors before metadata loads.
          }
        };
        if (inlineEl.readyState >= 1) {
          syncInline();
        } else {
          inlineEl.addEventListener('loadedmetadata', syncInline, { once: true });
        }
      }
    }

    setModalErrorState(null);
    setLightboxOpen(false);
  }, []);

  const openLightbox = useCallback(() => {
    previousFocusRef.current =
      document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const inlineEl = inlineVideoRef.current;
    const startAt = inlineEl?.currentTime || 0;
    resumeTimeRef.current = startAt;
    if (inlineEl) {
      try {
        inlineEl.pause();
      } catch {
        // Ignore pause errors when switching to cinema view.
      }
    }
    modalRetryAttemptRef.current = { key: videoKey, attempt: 0 };
    modalPendingAutoPlayRef.current = false;
    flushSync(() => {
      setModalErrorState(null);
      setModalRetryState({ key: videoKey, attempt: 0 });
      setInlineActive(true);
      setLightboxOpen(true);
    });
    configureInlineMobileVideo(inlineVideoRef.current);
    const modalEl = modalVideoRef.current;
    if (modalEl) {
      configureInlineMobileVideo(modalEl);
      if (startAt > 0) {
        if (modalEl.readyState >= 1) {
          try {
            modalEl.currentTime = startAt;
          } catch {
            // Ignore seek errors before metadata loads.
          }
        } else {
          modalEl.addEventListener(
            'loadedmetadata',
            () => {
              try {
                modalEl.currentTime = startAt;
              } catch {
                // Ignore seek errors before metadata loads.
              }
            },
            { once: true },
          );
        }
      }
      modalEl.play().catch(() => {});
    }
  }, [videoKey]);

  useEffect(() => {
    if (!lightboxOpen) return;

    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    closeBtnRef.current?.focus({ preventScroll: true });

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        closeLightbox();
      }
    };
    document.addEventListener('keydown', onKeyDown);

    return () => {
      document.removeEventListener('keydown', onKeyDown);
      document.body.style.overflow = prevOverflow;
      const prev = previousFocusRef.current;
      if (prev && prev.isConnected) {
        prev.focus({ preventScroll: true });
      } else {
        (inlineExpandBtnRef.current ?? posterExpandBtnRef.current)?.focus({ preventScroll: true });
      }
    };
  }, [lightboxOpen, closeLightbox]);

  const stage = (
    <div className={variant === 'inline' ? 'video-stage video-stage-inline' : 'video-stage'}>
      <div className="video-cinema-frame" data-video-slug={slug}>
        {!inlineActive ? (
          <>
            <button
              type="button"
              className="video-poster-trigger"
              onClick={startInline}
              aria-label={`Play ${title} (${duration})`}
            >
              <img
                className="video-poster-img"
                src={posterSrc}
                alt={title}
                width={1280}
                height={720}
                decoding="async"
              />
              <span className="video-poster-scrim" aria-hidden="true" />
              <span className="video-play-orb" aria-hidden="true">
                <svg className="video-play-orb-svg" viewBox="0 0 68 68" fill="none">
                  <circle
                    className="video-play-orb-bg"
                    cx="34"
                    cy="34"
                    r="32.75"
                    fill="rgba(14, 17, 23, 0.68)"
                    stroke="rgba(244, 247, 251, 0.48)"
                    strokeWidth="1.5"
                  />
                  <path d="M27.5 22.5L46 34L27.5 45.5V22.5Z" fill="currentColor" />
                </svg>
              </span>
            </button>

            <div className="video-poster-meta">
              <span className="video-poster-title">{title}</span>
              <div className="video-poster-controls">
                <span className="video-duration-pill mono">{duration}</span>
                <button
                  ref={posterExpandBtnRef}
                  type="button"
                  className="video-expand-btn"
                  onClick={openLightbox}
                  aria-label={`Expand ${title} to cinema view`}
                >
                  <ExpandIcon />
                  <span>Expand</span>
                </button>
              </div>
            </div>
          </>
        ) : (
          <>
            <video
              key={videoKey}
              ref={inlineVideoRef}
              className="video-player"
              controls
              playsInline
              preload={lightboxOpen ? 'none' : 'auto'}
              poster={posterSrc}
              src={withRetryParam(videoUrl, inlineRetryAttempt)}
              onLoadedMetadata={() => inlineCaptionsRef.current?.()}
              onCanPlay={() => setInlineErrorState(null)}
              onPlaying={() => setInlineErrorState(null)}
              onError={(event) => {
                const el = event.currentTarget;
                const currentAttempt =
                  inlineRetryAttemptRef.current.key === videoKey
                    ? inlineRetryAttemptRef.current.attempt
                    : 0;
                if (currentAttempt === 0) {
                  inlineRetryAttemptRef.current = { key: videoKey, attempt: 1 };
                  inlinePendingAutoPlayRef.current = true;
                  setInlineErrorState(null);
                  setInlineRetryState({ key: videoKey, attempt: 1 });
                  return;
                }
                setInlineErrorState({
                  key: videoKey,
                  diag: readVideoErrorDiagnostics(el),
                });
              }}
            />
            <button
              ref={inlineExpandBtnRef}
              type="button"
              className="video-expand-btn video-expand-floating"
              onClick={openLightbox}
              aria-label={`Expand ${title} to cinema view`}
            >
              <ExpandIcon />
              <span>Expand</span>
            </button>
          </>
        )}
      </div>
      {inlineError && (
        <VideoErrorFallback
          error={inlineError}
          videoUrl={videoUrl}
          onRetry={retryInline}
        />
      )}
    </div>
  );

  const lightbox =
    lightboxOpen && typeof document !== 'undefined'
      ? createPortal(
          <div
            className="video-lightbox-backdrop"
            role="dialog"
            aria-modal="true"
            aria-label={title}
            onClick={(event) => {
              if (event.target === event.currentTarget) {
                closeLightbox();
              }
            }}
          >
            <div className="video-lightbox-shell">
              <div className="video-lightbox-bar">
                <span className="video-lightbox-title">{title}</span>
                <button
                  ref={closeBtnRef}
                  type="button"
                  className="video-lightbox-close"
                  onClick={closeLightbox}
                  aria-label="Close cinema view"
                >
                  <svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                    <path
                      d="M3.5 3.5L12.5 12.5M12.5 3.5L3.5 12.5"
                      stroke="currentColor"
                      strokeWidth="1.7"
                      strokeLinecap="round"
                    />
                  </svg>
                  <span>Close</span>
                </button>
              </div>
              <div className="video-lightbox-stage">
                <video
                  key={`modal-${videoKey}`}
                  ref={modalVideoRef}
                  className="video-player"
                  controls
                  playsInline
                  preload="auto"
                  poster={posterSrc}
                  src={withRetryParam(videoUrl, modalRetryAttempt)}
                  onLoadedMetadata={() => modalCaptionsRef.current?.()}
                  onCanPlay={() => setModalErrorState(null)}
                  onPlaying={() => setModalErrorState(null)}
                  onError={(event) => {
                    const el = event.currentTarget;
                    const currentAttempt =
                      modalRetryAttemptRef.current.key === videoKey
                        ? modalRetryAttemptRef.current.attempt
                        : 0;
                    if (currentAttempt === 0) {
                      modalRetryAttemptRef.current = { key: videoKey, attempt: 1 };
                      modalPendingAutoPlayRef.current = true;
                      setModalErrorState(null);
                      setModalRetryState({ key: videoKey, attempt: 1 });
                      return;
                    }
                    setModalErrorState({
                      key: videoKey,
                      diag: readVideoErrorDiagnostics(el),
                    });
                  }}
                />
              </div>
              {modalError && (
                <VideoErrorFallback
                  error={modalError}
                  videoUrl={videoUrl}
                  onRetry={retryModal}
                  inLightbox
                />
              )}
            </div>
          </div>,
          document.body,
        )
      : null;

  if (variant === 'inline') {
    return (
      <>
        <div role="region" aria-label={title}>
          {stage}
        </div>
        {lightbox}
      </>
    );
  }

  return (
    <>
      <section className="video-explainer-band" aria-label={title}>
        <div className="container">{stage}</div>
      </section>
      {lightbox}
    </>
  );
}
