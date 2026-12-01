# Build context: the repository root (see docker-compose.yml and /.dockerignore),
# because the app bundles the practical examples' own engine code from practical/.

# 1) Build the single-page app
FROM node:22-alpine AS build
WORKDIR /app/webapp/frontend
COPY webapp/frontend/package.json webapp/frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY webapp/frontend/ ./
COPY practical/ /app/practical/
RUN npm run build

# 2) Serve it with nginx, forwarding /api to the backend container
FROM nginx:1.27-alpine
COPY webapp/frontend/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/webapp/frontend/dist /usr/share/nginx/html
EXPOSE 80
