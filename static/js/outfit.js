"use strict";
(() => {
  const form = document.querySelector('#outfit-form');
  const gallery = JSON.parse(document.querySelector('#outfit-data').textContent);
  const items = document.querySelector('#outfit-items');
  const template = document.querySelector('#outfit-item-template');
  const maxItems = Number(form.dataset.maxItems);
  const addButton = document.querySelector('#outfit-add');
  const error = document.querySelector('#outfit-error');
  const resultPanel = document.querySelector('#outfit-results');
  const state = document.querySelector('#outfit-state');
  const grid = document.querySelector('#outfit-grid');
  const count = document.querySelector('#outfit-count');
  const submit = document.querySelector('#outfit-submit');
  const target = document.querySelector('#outfit-target');
  const searchText = value => value.toLowerCase().normalize('NFD').replace(/\p{Diacritic}/gu, '').replace(/đ/g, 'd');
  const catalogOptions = template.content.querySelector('[data-catalog-search]')
    ? Object.entries(gallery.items).map(([id, item]) => ({
      id, label: item.label, terms: searchText(`${id} ${item.label} ${gallery.categories[item.category]}`),
    })) : [];
  const previewUrls = new Map();
  let pending = null;

  function showState(kind, title, message) {
    state.dataset.state = kind;
    state.hidden = false;
    grid.hidden = true;
    grid.replaceChildren();
    document.querySelector('#outfit-state-title').textContent = title;
    document.querySelector('#outfit-state-message').textContent = message;
    count.textContent = 'Chưa có kết quả';
    resultPanel.setAttribute('aria-busy', String(kind === 'loading'));
    submit.disabled = kind === 'loading';
  }

  function resetResults() {
    pending?.abort();
    pending = null;
    error.hidden = true;
    showState('empty', 'Hoàn thiện bộ đồ của bạn', 'Chọn món đang có và danh mục bạn muốn phối cùng.');
  }

  function releasePreview(row) {
    const url = previewUrls.get(row);
    if (url) URL.revokeObjectURL(url);
    previewUrls.delete(row);
  }

  function updatePreview(row) {
    const source = row.querySelector('[data-source]').value;
    const uploading = source === 'upload';
    const item = source === 'fashioniq' ? gallery.fashioniq : gallery.items[row.querySelector('[data-catalog-item]').value];
    const file = row.querySelector('[data-file]').files[0];
    const preview = row.querySelector('[data-preview]');
    const fashioniqFields = row.querySelector('[data-fashioniq-fields]');
    if (fashioniqFields) fashioniqFields.hidden = source !== 'fashioniq';
    row.querySelector('[data-catalog-fields]').hidden = source !== 'catalog';
    row.querySelector('[data-upload-fields]').hidden = !uploading;
    releasePreview(row);
    let url = item?.image_url;
    if (uploading) {
      url = file && file.size <= 10 * 1024 * 1024 ? URL.createObjectURL(file) : null;
      if (url) previewUrls.set(row, url);
    }
    if (url) preview.src = url;
    else preview.removeAttribute('src');
    preview.hidden = !url;
    preview.alt = uploading ? (file?.name || '') : (item?.label || '');
  }

  function updateRowLabels() {
    const rows = [...items.children];
    addButton.disabled = rows.length >= maxItems;
    rows.forEach((row, index) => {
      row.querySelector('[data-item-title]').textContent = `Món ${index + 1}`;
      const remove = row.querySelector('[data-remove]');
      remove.disabled = rows.length === 1;
      remove.setAttribute('aria-label', `Xóa món ${index + 1}`);
    });
  }

  function filterCatalog(select, query, selected) {
    const words = searchText(query).trim().split(/\s+/);
    const matches = catalogOptions.filter(option => words.every(word => option.terms.includes(word))).slice(0, 40);
    if (selected && !matches.some(option => option.id === selected)) {
      matches.unshift({id: selected, label: gallery.items[selected].label});
    }
    select.replaceChildren(new Option(matches.length ? 'Chọn một món' : 'Không tìm thấy món', ''));
    for (const match of matches) select.add(new Option(match.label, match.id));
    select.value = selected;
  }

  function addRow(itemId = '', source = 'catalog') {
    if (items.children.length >= maxItems) return null;
    const row = template.content.firstElementChild.cloneNode(true);
    row.querySelector('[data-source]').value = source;
    const select = row.querySelector('[data-catalog-item]');
    if (catalogOptions.length) filterCatalog(select, '', itemId);
    else select.value = itemId;
    items.append(row);
    updatePreview(row);
    updateRowLabels();
    return row;
  }

  addRow('', gallery.fashioniq ? 'fashioniq' : 'catalog');
  addButton.addEventListener('click', () => {
    const row = addRow();
    if (!row) return;
    resetResults();
    (row.querySelector('[data-catalog-search]') || row.querySelector('[data-catalog-item]')).focus();
  });
  document.querySelector('#outfit-example')?.addEventListener('click', () => {
    for (const row of items.children) releasePreview(row);
    items.replaceChildren();
    gallery.example.forEach(itemId => addRow(itemId));
    target.value = gallery.target;
    resetResults();
  });
  items.addEventListener('click', event => {
    const remove = event.target.closest('[data-remove]');
    if (!remove || items.children.length === 1) return;
    const row = remove.closest('[data-outfit-item]');
    releasePreview(row);
    row.remove();
    updateRowLabels();
    resetResults();
    addButton.focus();
  });
  form.addEventListener('change', event => {
    const row = event.target.closest('[data-outfit-item]');
    if (row) updatePreview(row);
    resetResults();
  });
  items.addEventListener('input', event => {
    if (!event.target.matches('[data-catalog-search]')) return;
    const select = event.target.closest('[data-catalog-fields]').querySelector('[data-catalog-item]');
    filterCatalog(select, event.target.value, select.value);
  });
  items.addEventListener('keydown', event => {
    if (event.key === 'Enter' && event.target.matches('[data-catalog-search]')) {
      event.preventDefault();
      event.target.closest('[data-catalog-fields]').querySelector('[data-catalog-item]').focus();
    }
  });

  function readOutfit(body) {
    const entries = [];
    const seen = new Set();
    let usesFashionIq = false;
    for (const [index, row] of [...items.children].entries()) {
      const source = row.querySelector('[data-source]');
      if (source.value === 'catalog') {
        const select = row.querySelector('[data-catalog-item]');
        if (!select.value) { select.focus(); throw new Error(`Chọn món ${index + 1} trong kho Polyvore.`); }
        if (seen.has(select.value)) { select.focus(); throw new Error('Mỗi món trong kho chỉ cần chọn một lần.'); }
        entries.push({item_id: select.value});
        seen.add(select.value);
      } else if (source.value === 'fashioniq') {
        const category = row.querySelector('[data-fashioniq-category]').value;
        if (usesFashionIq) { source.focus(); throw new Error('Ảnh FashionIQ chỉ cần chọn một lần.'); }
        entries.push({fashioniq_id: gallery.fashioniq.id, category});
        usesFashionIq = true;
      } else {
        const input = row.querySelector('[data-file]');
        const file = input.files[0];
        const category = row.querySelector('[data-upload-category]');
        if (!file) { input.focus(); throw new Error(`Tải ảnh cho món ${index + 1}.`); }
        if (file.size === 0 || file.size > 10 * 1024 * 1024) {
          input.focus();
          throw new Error('Ảnh phải có dung lượng lớn hơn 0 và tối đa 10 MB.');
        }
        if (!category.value) { category.focus(); throw new Error(`Chọn danh mục cho món ${index + 1}.`); }
        entries.push({category: category.value});
        body.append(`image-${index}`, file);
      }
    }
    return entries;
  }

  function renderResults(results, model) {
    if (!results.length) {
      showState('empty', 'Chưa có món phù hợp', 'Hãy chọn một danh mục khác để tìm thêm món phối cùng.');
      return;
    }
    const cardTemplate = document.querySelector('#outfit-card-template');
    const scoreFormat = new Intl.NumberFormat('vi-VN', {maximumFractionDigits: 3, minimumFractionDigits: 3});
    const scoreLabel = model === 'csanet_fashion_clip' ? 'Khoảng cách' : 'Điểm tương hợp';
    for (const item of results) {
      const card = cardTemplate.content.cloneNode(true);
      const image = card.querySelector('[data-image]');
      image.src = item.image_url;
      image.alt = item.label;
      card.querySelector('[data-rank]').textContent = `Hạng ${item.rank}`;
      card.querySelector('[data-category]').textContent = gallery.categories[item.category];
      card.querySelector('[data-name]').textContent = item.label;
      card.querySelector('[data-score]').textContent = `${scoreLabel}: ${scoreFormat.format(item.score)}`;
      grid.append(card);
    }
    state.dataset.state = 'success';
    state.hidden = true;
    grid.hidden = false;
    count.textContent = `${results.length} kết quả`;
  }

  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (pending) return;
    const body = new FormData();
    try {
      body.append('outfit', JSON.stringify({
        items: readOutfit(body), target: target.value,
        model: document.querySelector('#outfit-model').value,
        top_k: Number(document.querySelector('#outfit-top-k').value),
      }));
    } catch (validationError) {
      error.textContent = validationError.message;
      error.hidden = false;
      return;
    }
    error.hidden = true;
    const controller = new AbortController();
    pending = controller;
    showState('loading', 'Đang tìm món phối cùng…', 'Ảnh tải lên có thể cần thêm thời gian ở lượt đầu.');
    if (window.matchMedia('(max-width: 767px)').matches) resultPanel.scrollIntoView({block: 'start'});
    try {
      const response = await fetch(form.dataset.searchUrl, {method: 'POST', body, signal: controller.signal});
      const payload = await response.json();
      if (pending !== controller) return;
      if (response.ok) renderResults(payload.results, payload.model);
      else showState('error', 'Chưa thể gợi ý phối đồ', payload.error);
    } catch (requestError) {
      if (pending === controller) showState('error', 'Chưa thể gợi ý phối đồ', 'Không thể liên hệ máy chủ VisFit. Hãy thử lại.');
    } finally {
      if (pending === controller) {
        pending = null;
        submit.disabled = false;
        resultPanel.setAttribute('aria-busy', 'false');
      }
    }
  });
  window.addEventListener('pagehide', event => {
    if (!event.persisted) for (const row of items.children) releasePreview(row);
  });
})();
