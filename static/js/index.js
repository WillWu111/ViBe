document.addEventListener('DOMContentLoaded', () => {
  const copyButton = document.querySelector('[data-copy-target]');
  if (!copyButton) return;

  copyButton.addEventListener('click', async () => {
    const target = document.getElementById(copyButton.dataset.copyTarget);
    if (!target) return;

    const originalLabel = copyButton.textContent;
    try {
      await navigator.clipboard.writeText(target.textContent.trim());
      copyButton.textContent = 'Copied';
    } catch (_error) {
      copyButton.textContent = 'Select & copy';
    }

    window.setTimeout(() => {
      copyButton.textContent = originalLabel;
    }, 1800);
  });
});
