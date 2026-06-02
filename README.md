import java.util.Arrays;

// ==========================================
// 1. CLASE DE UTILIDADES MATEMÁTICAS
// ==========================================
class MatrixMath {

    // Transpuesta de una matriz
    public static double[][] transpose(double[][] matrix) {
        int rows = matrix.length;
        int cols = matrix[0].length;
        double[][] result = new double[cols][rows];
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                result[j][i] = matrix[i][j];
            }
        }
        return result;
    }

    // Multiplicación de dos matrices (A * B)
    public static double[][] multiply(double[][] A, double[][] B) {
        int rowsA = A.length;
        int colsA = A[0].length;
        int colsB = B[0].length;
        double[][] result = new double[rowsA][colsB];
        for (int i = 0; i < rowsA; i++) {
            for (int j = 0; j < colsB; j++) {
                for (int k = 0; k < colsA; k++) {
                    result[i][j] += A[i][k] * B[k][j];
                }
            }
        }
        return result;
    }

    // Multiplicación de una matriz por un vector (A * y)
    public static double[] multiply(double[][] A, double[] y) {
        int rows = A.length;
        int cols = A[0].length;
        double[] result = new double[rows];
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                result[i] += A[i][j] * y[j];
            }
        }
        return result;
    }

    // Inversa de una matriz usando la eliminación de Gauss-Jordan
    public static double[][] invert(double[][] matrix) {
        int n = matrix.length;
        double[][] augmented = new double[n][2 * n];
        
        // Crear matriz aumentada [A | I]
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                augmented[i][j] = matrix[i][j];
            }
            augmented[i][i + n] = 1.0;
        }

        // Gauss-Jordan
        for (int i = 0; i < n; i++) {
            // Pivotar
            double pivot = augmented[i][i];
            if (Math.abs(pivot) < 1e-10) {
                throw new ArithmeticException("La matriz es singular y no se puede invertir.");
            }
            for (int j = 0; j < 2 * n; j++) {
                augmented[i][j] /= pivot;
            }
            for (int k = 0; k < n; k++) {
                if (k != i) {
                    double factor = augmented[k][i];
                    for (int j = 0; j < 2 * n; j++) {
                        augmented[k][j] -= factor * augmented[i][j];
                    }
                }
            }
        }

        // Extraer la matriz inversa
        double[][] inverse = new double[n][n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                inverse[i][j] = augmented[i][j + n];
            }
        }
        return inverse;
    }
}

// ==========================================
// 2. CLASE DE ALMACENAMIENTO DE DATOS (DATASET)
// ==========================================
class ChemicalDataset {
    private double[][] X; // Matriz de características (incluye columna de 1s para intercepto)
    private double[] y;   // Vector de variables respuesta (yield)

    // El dataset se define directamente en el constructor como pide la especificación
    public ChemicalDataset() {
        // Representación de 17 experimentos químicos ficticios para Regresión Lineal Múltiple (MLR)
        // Estructura de X: [1, x1 (químico 1), x2 (químico 2)]
        this.X = new double[][] {
            {1, 1.5, 2.4}, {1, 2.0, 3.1}, {1, 1.8, 2.9}, {1, 2.5, 3.8}, {1, 3.0, 4.0},
            {1, 1.2, 1.9}, {1, 3.5, 4.8}, {1, 2.2, 3.0}, {1, 2.9, 3.9}, {1, 4.0, 5.2},
            {1, 2.1, 2.8}, {1, 1.7, 2.6}, {1, 3.2, 4.3}, {1, 2.7, 3.5}, {1, 1.1, 1.7},
            {1, 3.8, 5.0}, {1, 2.4, 3.3}
        };

        // Valores de rendimiento ("yield" - ej. dureza/flexibilidad) correspondientes
        this.y = new double[] {
            12.5, 15.1, 14.2, 18.3, 20.2, 
            10.1, 24.5, 15.9, 19.8, 27.1, 
            15.0, 13.4, 21.9, 17.5, 9.3, 
            25.8, 16.2
        };
    }

    public double[][] getX() { return X; }
    public double[] getY() { return y; }
}

// ==========================================
// 3. CLASE DEL MODELO DE REGRESIÓN (LSR)
// ==========================================
class LeastSquaredRegressor {
    private double[] betas; // Parámetros óptimos calculados

    public LeastSquaredRegressor() {
        this.betas = null;
    }

    // Ajustar el modelo usando la ecuación matricial Beta = (X^T * X)^(-1) * X^T * y
    public void train(ChemicalDataset dataset) {
        double[][] X = dataset.getX();
        double[] y = dataset.getY();

        // 1. X^T (Transpuesta de X)
        double[][] XT = MatrixMath.transpose(X);

        // 2. X^T * X
        double[][] XTX = MatrixMath.multiply(XT, X);

        // 3. (X^T * X)^(-1) (Inversa)
        double[][] XTX_inverse = MatrixMath.invert(XTX);

        // 4. (X^T * X)^(-1) * X^T
        double[][] XTX_inv_XT = MatrixMath.multiply(XTX_inverse, XT);

        // 5. Beta = [(X^T * X)^(-1) * X^T] * y
        this.betas = MatrixMath.multiply(XTX_inv_XT, y);
    }

    // Imprimir la ecuación de regresión estimada
    public void printEquation() {
        if (betas == null) {
            System.out.println("El modelo no ha sido entrenado aún.");
            return;
        }
        System.out.println("=================================================================");
        System.out.println("ECUACIÓN DE REGRESIÓN MÚLTIPLE (MLR):");
        System.out.printf("Yield = %.4f + (%.4f * x1) + (%.4f * x2)\n", betas[0], betas[1], betas[2]);
        System.out.println("=================================================================\n");
    }

    // Simular/Predecir un experimento dado x1 y x2
    public double predict(double x1, double x2) {
        if (betas == null) {
            throw new IllegalStateException("El modelo debe entrenarse antes de predecir.");
        }
        // Yield = Beta0 + Beta1*x1 + Beta2*x2
        return betas[0] + (betas[1] * x1) + (betas[2] * x2);
    }
}

// ==========================================
// 4. CLASE PRINCIPAL (ORQUESTADOR)
// ==========================================
public class Main {
    public static void main(String[] args) {
        // Instanciar los datos (17 Experimentos cargados mediante constructor)
        ChemicalDataset dataset = new ChemicalDataset();

        // Instanciar e implementar el modelo matricial Orientado a Objetos
        LeastSquaredRegressor model = new LeastSquaredRegressor();
        
        // Entrenar aplicando la fórmula Beta = (X^T * X)^-1 * X^T * y
        model.train(dataset);

        // Output 1: Imprimir la ecuación del modelo sustituyendo los parámetros calculados
        model.printEquation();

        // Output 2: Simular al menos 5 experimentos con valores desconocidos de x1 y x2
        System.out.println("SIMULACIÓN DE 5 EXPERIMENTOS QUÍMICOS NUEVOS:");
        System.out.println("-----------------------------------------------------------------");
        System.out.printf("%-12s | %-10s | %-10s | %-15s\n", "Experimento", "Químico x1", "Químico x2", "Predicción Yield");
        System.out.println("-----------------------------------------------------------------");

        // Casos de prueba de simulación (valores inventados de x1 y x2)
        double[][] nuevosExperimentos = {
            {2.3, 3.5},
            {1.0, 2.0},
            {3.9, 4.9},
            {0.5, 1.2},
            {2.8, 3.7}
        };

        for (int i = 0; i < nuevosExperimentos.length; i++) {
            double x1 = nuevosExperimentos[i][0];
            double x2 = nuevosExperimentos[i][1];
            double predictedYield = model.predict(x1, x2);
            
            System.out.printf("Simulación %d  | %-10.2f | %-10.2f | %-15.4f unidades\n", 
                              (i + 1), x1, x2, predictedYield);
        }
        System.out.println("-----------------------------------------------------------------");
    }
}
