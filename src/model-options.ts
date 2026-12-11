export const modelOptions = {
  knn: { name: 'KNN', id: 'boom-pap-knn-v1' },
  rf: { name: 'Random forest', id: 'boom-pap-rf-v1' },
  svm: { name: 'Linear SVM', id: 'boom-pap-svm-v1' },
  rbf: { name: 'RBF SVM', id: 'boom-pap-rbf-v1' },
};
export type ModelArchitecture = keyof typeof modelOptions;
export const modelArchitectures = Object.keys(modelOptions) as ModelArchitecture[];
export const starterModelOptions = {
  knn: { name: 'Starter KNN', id: 'boom-pap-knn-starter-v1' },
  rf: { name: 'Starter Random Forest', id: 'boom-pap-rf-starter-v1' },
  svm: { name: 'Starter Linear SVM', id: 'boom-pap-svm-starter-v1' },
  rbf: { name: 'Starter RBF SVM', id: 'boom-pap-rbf-starter-v1' },
};

const storageKey = 'boom-boom-model';

export function savedModel(): ModelArchitecture {
  try {
    const saved = localStorage.getItem(storageKey);
    if (saved && Object.hasOwn(modelOptions, saved)) return saved as ModelArchitecture;
  } catch {
    // The selector still works when browser storage is unavailable.
  }
  return 'rf';
}

export function saveModel(architecture: ModelArchitecture): void {
  try {
    localStorage.setItem(storageKey, architecture);
  } catch {
    // Keep the selection for the current page.
  }
}
