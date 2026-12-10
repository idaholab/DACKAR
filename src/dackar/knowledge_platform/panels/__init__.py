"""Dashboard panels: one folder per panel, shown in order when the findings it needs exist.

A panel folder holds:

- ``panel.html``: its section. ``{{mark}}`` is replaced by the section mark (numbered from the panels
  shown, so adding or dropping one renumbers the rest);
- ``panel.js``: its script, run in a block of its own after the page frame's shared helpers
  (``D``, ``$``, ``fmt``, ``pct``, ``esc``, ``SITES``, ``SN``, ``SC``, ``H``, ``T``, ``CV``);
- ``panel.py``: ``NEEDS``, the findings it needs (method codes, or ``code:mode``); ``ORDER``, its
  place on the page (a plant profile can override with ``dashboard.panel_order``); ``KEY``, its key
  in the page data, and ``data(F, profile, sites, text)`` returning that data (``None``: nothing to
  show, the panel is skipped); optional ``MARK`` (a fixed mark) and ``SUBOF`` (marked as a sub-section
  of another panel, "6b" under "6", when that panel is shown).

Adding a panel is adding a folder; nothing else changes. ``page.html`` is the frame: styles, header,
headline and the helpers. Shared Python helpers are in ``common.py``.
"""
