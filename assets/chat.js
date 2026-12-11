async () => {
  const coreUrl = performance.getEntriesByType('resource')
    .map(entry => entry.name).find(url => /\/assets\/core-[^/]+\.js(?:\?|$)/.test(url));
  if (coreUrl) {
    try {
      const ui = await import(coreUrl);
      if (typeof ui.changeLocale === 'function') ui.changeLocale('en');
    } catch (error) {
      console.warn('Could not set the built-in UI language.', error);
    }
  }
  if (window.__fishResearchEnterHandler) return;
  window.__fishResearchEnterHandler = true;
  const collapseSidebar = () => {
    if (window.innerWidth >= 768) return;
    const sidebar = document.querySelector('#research-sidebar');
    if (sidebar?.classList.contains('open')) sidebar.querySelector('.toggle-button')?.click();
  };
  let narrow = window.innerWidth < 768;
  const ready = new MutationObserver(() => {
    if (document.querySelector('#research-sidebar')) {
      collapseSidebar();
      ready.disconnect();
    }
  });
  ready.observe(document.body, {childList:true, subtree:true});
  if (document.querySelector('#research-sidebar')) { collapseSidebar(); ready.disconnect(); }
  window.addEventListener('resize', () => {
    const next = window.innerWidth < 768;
    if (next && !narrow) collapseSidebar();
    narrow = next;
  });
  document.addEventListener('click', event => {
    if (event.target.closest('#new-chat, #chat-history label')) setTimeout(collapseSidebar, 20);
  });
  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Enter' || event.shiftKey || event.isComposing || event.keyCode === 229) return;
    const input = event.target;
    if (!(input instanceof HTMLTextAreaElement) || !input.closest('#question-box')) return;
    event.preventDefault();
    event.stopPropagation();
    const button = document.querySelector('#send-message');
    if (button && !button.disabled) button.click();
  }, true);
}
