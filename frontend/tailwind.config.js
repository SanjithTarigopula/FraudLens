/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx,ts,tsx}"],
  theme: {
    extend: {
      colors: {
        canvas: "#09090B",
        surface: "#111114",
        card: "#19191E",
        accent: {
          blue: "#60A5FA",
          indigo: "#818CF8",
          lavender: "#C4B5FD",
          cyan: "#67E8F9",
        },
        fraud: "#F87171",
        legit: "#4ADE80",
      },
      fontFamily: {
        sans: ["Inter", "-apple-system", "BlinkMacSystemFont", "Segoe UI", "Roboto", "sans-serif"],
        mono: ["JetBrains Mono", "SF Mono", "Menlo", "Consolas", "monospace"],
      },
    },
  },
  plugins: [],
};
