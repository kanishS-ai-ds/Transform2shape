/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx,ts,tsx}"],
  theme: {
    extend: {
      colors: {
        alabaster: "#F7F5F0",
        stoneCard: "#EFECE6",
        stoneBorder: "#DFDBD2",
        charcoal: "#1E1D1B",
        slateMuted: "#5C5852",
        terracotta: "#C85A32",
        sage: "#4A7C59",
      },
      fontFamily: {
        sans: ["Plus Jakarta Sans", "Inter", "system-ui", "sans-serif"],
        mono: ["JetBrains Mono", "monospace"],
      },
    },
  },
  plugins: [],
};
