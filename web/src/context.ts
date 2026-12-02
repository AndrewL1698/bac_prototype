import { createContext, useContext } from "react";
import type { Info } from "./api";

/** app_info, loaded once after sign-in (null until then). */
export const InfoContext = createContext<Info | null>(null);
export const useInfo = () => useContext(InfoContext);
